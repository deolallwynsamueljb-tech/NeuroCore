/*
 * neurohazard_esp32.ino — NeuroHazard edge firmware
 * ==================================================
 * TinyML pipeline-hazard monitor for RV32I instruction streams.
 *
 * Runs the INT8 model produced by src/train_model.py under TensorFlow Lite
 * for Microcontrollers, and drives the alert peripherals.
 *
 * Target      : ESP32-WROOM-32 @ 240 MHz (also builds for STM32F411 @ 80 MHz)
 * Libraries   : Arduino_TensorFlowLite (or esp-tflite-micro), Adafruit_SSD1306
 * Model       : results/neurohazard_model.h  (7.66 KB INT8, 3,892 parameters)
 *
 * Wiring
 * ------
 *   GPIO 25 -> Red LED   (+220R to GND)   hazard asserted
 *   GPIO 26 -> Green LED (+220R to GND)   normal execution
 *   GPIO 27 -> Passive buzzer                audible alert
 *   GPIO 21 -> SSD1306 SDA
 *   GPIO 22 -> SSD1306 SCL
 *
 * Input path
 * ----------
 * Instruction windows arrive over UART at 921600 baud as one CSV line per
 * fetch:  opclass,rd,rs1,rs2,taken   (host side: tools/stream_trace.py)
 * On a real SoC these fields would instead be tapped from the IF/ID pipeline
 * register or a trace port (RISC-V E-Trace / Nexus).
 *
 * Author: Helen Soffia | Subject: AI for Chip
 */

#include <TensorFlowLite.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/micro/system_setup.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#include "neurohazard_model.h"

// ---------------------------------------------------------------- pins
#define PIN_LED_RED    25
#define PIN_LED_GREEN  26
#define PIN_BUZZER     27
#define OLED_W 128
#define OLED_H  64

Adafruit_SSD1306 display(OLED_W, OLED_H, &Wire, -1);

// ---------------------------------------------------------------- model
constexpr int kWindow      = 4;    // current instruction + 3 predecessors
constexpr int kOpClasses   = 7;    // ALU_R ALU_I LOAD STORE BRANCH JUMP UPPER
constexpr int kRegBits     = 6;    // 1 validity bit + 5-bit index
constexpr int kPerInstr    = kOpClasses + 3 * kRegBits;   // 25
constexpr int kFeatures    = kWindow * kPerInstr + 2;     // 102
constexpr int kClasses     = 4;

constexpr int kArenaSize = 12 * 1024;
alignas(16) static uint8_t tensor_arena[kArenaSize];

const tflite::Model*      model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor*             input  = nullptr;
TfLiteTensor*             output = nullptr;

const char* kClassName[kClasses] = {"NORMAL", "DATA HZ", "CTRL HZ", "STRUCT HZ"};

// ---------------------------------------------------------------- window
struct Fetch { int8_t opclass; int8_t rd; int8_t rs1; int8_t rs2; int8_t taken; };
Fetch window_buf[kWindow];
uint32_t class_count[kClasses] = {0, 0, 0, 0};
uint32_t total_fetches = 0;
uint32_t stall_estimate = 0;

static const int kStallCost[kClasses] = {0, 2, 1, 1};

// ---------------------------------------------------------------- helpers
static void encodeReg(float* dst, int8_t v) {
  if (v < 0 || v >= 32) { for (int i = 0; i < kRegBits; i++) dst[i] = 0.0f; return; }
  dst[0] = 1.0f;
  for (int b = 0; b < 5; b++) dst[b + 1] = (float)((v >> b) & 1);
}

/* Builds the 102-float feature vector exactly as src/generate_dataset.py does.
   Any divergence here silently destroys accuracy, so the two implementations
   are validated against each other by tools/check_parity.py. */
static void buildFeatures(float* f) {
  int p = 0;
  for (int k = 0; k < kWindow; k++) {
    const Fetch& w = window_buf[k];
    for (int c = 0; c < kOpClasses; c++) f[p++] = (w.opclass == c) ? 1.0f : 0.0f;
    encodeReg(f + p, w.rd);  p += kRegBits;
    encodeReg(f + p, w.rs1); p += kRegBits;
    encodeReg(f + p, w.rs2); p += kRegBits;
  }
  f[p++] = (float)(window_buf[1].taken > 0);   // branch resolution, slot -1
  f[p++] = (float)(window_buf[2].taken > 0);   // branch resolution, slot -2
}

static void alert(int cls, float conf, uint32_t us) {
  const bool hazard = (cls != 0);
  digitalWrite(PIN_LED_RED,   hazard ? HIGH : LOW);
  digitalWrite(PIN_LED_GREEN, hazard ? LOW  : HIGH);
  if (hazard) { tone(PIN_BUZZER, cls == 2 ? 2000 : 1200, 25); }

  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);  display.println(F("NEUROHAZARD RV32I"));
  display.drawFastHLine(0, 10, OLED_W, SSD1306_WHITE);

  display.setTextSize(2);
  display.setCursor(0, 16); display.println(kClassName[cls]);

  display.setTextSize(1);
  display.setCursor(0, 38);
  display.printf("conf %3d%%  %luus\n", (int)(conf * 100), (unsigned long)us);
  display.setCursor(0, 48);
  display.printf("N%lu D%lu C%lu S%lu",
                 (unsigned long)class_count[0], (unsigned long)class_count[1],
                 (unsigned long)class_count[2], (unsigned long)class_count[3]);
  display.setCursor(0, 56);
  float cpi = 1.0f + (float)stall_estimate / (float)max(total_fetches, 1u);
  display.printf("est CPI %.3f", cpi);
  display.display();
}

// ---------------------------------------------------------------- setup
void setup() {
  Serial.begin(921600);
  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);

  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println(F("SSD1306 not found"));
    while (true) { delay(100); }
  }
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 24);
  display.println(F("NeuroHazard booting"));
  display.display();

  model = tflite::GetModel(neurohazard_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println(F("model schema mismatch"));
    while (true) { delay(100); }
  }

  static tflite::MicroMutableOpResolver<3> resolver;
  resolver.AddFullyConnected();
  resolver.AddRelu();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println(F("AllocateTensors failed - raise kArenaSize"));
    while (true) { delay(100); }
  }
  input  = interpreter->input(0);
  output = interpreter->output(0);

  Serial.printf("NeuroHazard ready. arena used = %u B, features = %d\n",
                (unsigned)interpreter->arena_used_bytes(), (int)input->bytes);

  for (int k = 0; k < kWindow; k++) window_buf[k] = {-1, -1, -1, -1, 0};
}

// ---------------------------------------------------------------- loop
void loop() {
  if (!Serial.available()) return;

  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  int v[5] = {-1, -1, -1, -1, 0};
  int idx = 0, from = 0;
  while (idx < 5) {
    int comma = line.indexOf(',', from);
    String tok = (comma < 0) ? line.substring(from) : line.substring(from, comma);
    v[idx++] = tok.toInt();
    if (comma < 0) break;
    from = comma + 1;
  }

  for (int k = kWindow - 1; k > 0; k--) window_buf[k] = window_buf[k - 1];
  window_buf[0] = {(int8_t)v[0], (int8_t)v[1], (int8_t)v[2], (int8_t)v[3], (int8_t)v[4]};

  static float feat[kFeatures];
  buildFeatures(feat);

  // float -> INT8 using the tensor's own quantization parameters
  const float scale = input->params.scale;
  const int   zp    = input->params.zero_point;
  for (int i = 0; i < kFeatures; i++) {
    int q = (int)lroundf(feat[i] / scale) + zp;
    input->data.int8[i] = (int8_t)constrain(q, -128, 127);
  }

  const uint32_t t0 = micros();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println(F("invoke failed"));
    return;
  }
  const uint32_t dt = micros() - t0;

  int best = 0;
  int8_t bestq = output->data.int8[0];
  for (int c = 1; c < kClasses; c++) {
    if (output->data.int8[c] > bestq) { bestq = output->data.int8[c]; best = c; }
  }
  const float conf = (bestq - output->params.zero_point) * output->params.scale;

  class_count[best]++;
  total_fetches++;
  stall_estimate += kStallCost[best];

  alert(best, conf, dt);

  // machine-readable log for the host-side plotter
  Serial.printf("%lu,%d,%.3f,%lu\n",
                (unsigned long)total_fetches, best, conf, (unsigned long)dt);
}
