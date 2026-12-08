/* Demo de cuantización: el mismo LLM en float32 y en int8 sobre un ESP32-S3 N16R8.
 *
 * Basado en esp32-llm de Dory (MIT) y llama2.c de Andrej Karpathy (MIT).
 *
 * Placa: "ESP32-S3 UNO" con módulo ESP32-S3-N16R8 (16 MB flash, 8 MB PSRAM
 * octal) y conversor USB-serie CH340 en el USB-C. La consola va por UART0.
 *
 * Se controla desde el monitor serie (idf.py monitor, 115200 baudios).
 */

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_random.h"
#include "esp_spiffs.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#define TAG "demo"
#define MB(x) ((double)(x) / (1024.0 * 1024.0))

typedef enum { ENGINE_F32, ENGINE_Q8 } engine_kind;

typedef struct {
  const char* name;
  engine_kind engine;
  const char* model;
  const char* tokenizer;
} model_entry;

static const model_entry MODELS[] = {
    {"stories260K float32", ENGINE_F32, "/spiffs/stories260K.bin", "/spiffs/tok512.bin"},
    {"stories260K int8", ENGINE_Q8, "/spiffs/stories260K-q80.bin", "/spiffs/tok512.bin"},
    {"stories3M   int8", ENGINE_Q8, "/spiffs/stories3M-q80.bin", "/spiffs/tok4096.bin"},
};

static struct {
  char prompt[128];
  float temperature;
  int steps;
  unsigned long long seed;
} g_cfg = {.prompt = "Once upon a time", .temperature = 0.0f, .steps = 256};

// ----------------------------------------------------------------------------
// entrada por el puerto serie

// Lee un byte sin bloquear; -1 si no hay. En ESP-IDF es getchar(); el sketch
// de Arduino la reemplaza por Serial.read() (ver arduino/llm_demo/llm_demo.ino).
__attribute__((weak)) int demo_platform_getc(void) { return getchar(); }

static int read_char(void) {
  while (1) {
    int c = demo_platform_getc();
    if (c != EOF && c != 0xFF) return c;
    vTaskDelay(pdMS_TO_TICKS(10));
  }
}

// Lee una línea con eco y borrado. Devuelve la longitud.
static int read_line(char* buf, int size) {
  int n = 0;
  while (1) {
    int c = read_char();
    if (c == '\r' || c == '\n') {
      printf("\n");
      break;
    }
    if ((c == 0x08 || c == 0x7F) && n > 0) {
      n--;
      printf("\b \b");
    } else if (c >= 0x20 && c < 0x7F && n < size - 1) {
      buf[n++] = (char)c;
      putchar(c);
    }
    fflush(stdout);
  }
  buf[n] = '\0';
  return n;
}

// ----------------------------------------------------------------------------
// impresión

static void print_token(const char* piece, void* user_data) {
  printf("%s", piece);
  fflush(stdout);
}

static void print_memory(void) {
  printf("  PSRAM libre: %.2f MB (bloque mayor %.2f MB) · RAM interna libre: %u KB\n",
         MB(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
         MB(heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM)),
         (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
}

static void print_menu(void) {
  printf("\n==================================================\n");
  printf("  Cuantización en vivo · ESP32-S3 N16R8\n");
  print_memory();
  printf("==================================================\n");
  for (int i = 0; i < 3; i++) {
    printf("  [%d] %s\n", i + 1, MODELS[i].name);
  }
  printf("  [4] stories3M   float32  (¿cabe en el chip?)\n");
  printf("  [c] comparar [1] vs [2]: mismo prompt, greedy\n");
  printf("  --------------------------------------------------\n");
  printf("  [p] prompt:      \"%s\"\n", g_cfg.prompt);
  printf("  [t] temperatura: %.2f%s\n", g_cfg.temperature,
         g_cfg.temperature == 0.0f ? "  (greedy, determinista)" : "");
  printf("  [n] tokens:      %d\n", g_cfg.steps);
  printf("  [s] semilla:     %llu\n", g_cfg.seed);
  printf("> ");
  fflush(stdout);
}

static double tok_per_s(const demo_run_stats* st) {
  return st->gen_us > 0 ? st->tokens * 1e6 / (double)st->gen_us : 0.0;
}

static void print_stats(const char* name, const demo_run_stats* st) {
  double tps = tok_per_s(st);
  printf("\n------------- %s -------------\n", name);
  printf("  arquitectura: dim=%d hidden=%d capas=%d cabezas=%d/%d vocab=%d\n", st->dim,
         st->hidden_dim, st->n_layers, st->n_heads, st->n_kv_heads, st->vocab_size);
  if (st->group_size)
    printf("  formato:      int8 + 1 escala float32 cada %d pesos\n", st->group_size);
  else
    printf("  formato:      float32\n");
  printf("  parámetros:   %lld\n", st->n_params);
  printf("  pesos:        %.2f MB  (%.2f bytes/parámetro)\n", MB(st->file_bytes),
         (double)st->file_bytes / (double)st->n_params);
  printf("  memoria:      PSRAM %.2f MB · RAM interna %u KB\n", MB(st->psram_used),
         (unsigned)(st->sram_used / 1024));
  printf("  carga:        %" PRId64 " ms\n", st->load_us / 1000);
  printf("  velocidad:    %.1f tok/s  (%.1f ms/token, %d tokens)\n", tps,
         tps > 0 ? 1000.0 / tps : 0.0, st->tokens);
  // Para generar cada token hay que leer todos los pesos una vez:
  // bytes por token × tokens por segundo = ancho de banda de memoria usado.
  printf("  lectura:      %.1f MB/s de pesos desde PSRAM\n", MB(st->file_bytes) * tps);
}

// ----------------------------------------------------------------------------
// acciones

static demo_gen_opts gen_opts(float temperature) {
  unsigned long long seed = g_cfg.seed ? g_cfg.seed : ((unsigned long long)esp_random() << 1) | 1;
  return (demo_gen_opts){
      .prompt = g_cfg.prompt,
      .temperature = temperature,
      .topp = 0.9f,
      .steps = g_cfg.steps,
      .seed = seed,
  };
}

static bool run_model(int idx, float temperature, demo_run_stats* st) {
  const model_entry* m = &MODELS[idx];
  demo_gen_opts opts = gen_opts(temperature);
  printf("\n>>> %s  (%s)\n\n", m->name, m->model);
  bool ok = m->engine == ENGINE_F32
                ? engine_f32_run(m->model, m->tokenizer, &opts, print_token, NULL, st)
                : engine_q8_run(m->model, m->tokenizer, &opts, print_token, NULL, st);
  if (!ok) {
    printf("No se pudo correr. ¿Flasheaste la partición SPIFFS? (idf.py flash)\n");
    return false;
  }
  print_stats(m->name, st);
  return true;
}

// [4] ¿Cabría stories3M en float32? Reservamos de verdad la memoria que haría falta.
static void try_f32_3m(void) {
  demo_run_stats st;
  if (!engine_q8_peek(MODELS[2].model, &st)) {
    printf("No encuentro %s\n", MODELS[2].model);
    return;
  }
  size_t need_f32 = (size_t)st.n_params * 4;
  printf("\n>>> stories3M en float32\n\n");
  printf("  parámetros:        %lld\n", st.n_params);
  printf("  en int8 ocupa:     %.2f MB\n", MB(st.file_bytes));
  printf("  en float32 ocupa:  %lld × 4 bytes = %.2f MB\n", st.n_params, MB(need_f32));
  print_memory();
  printf("  intentando reservar %.2f MB en PSRAM... ", MB(need_f32));
  fflush(stdout);
  void* p = heap_caps_malloc(need_f32, MALLOC_CAP_SPIRAM);
  if (p) {
    heap_caps_free(p);
    printf("¡sí cupo! (inesperado)\n");
  } else {
    printf("NULL.\n\n  No cabe. Con 8 MB de PSRAM, la única forma de correr\n"
           "  este modelo aquí es con int8: opción [3].\n");
  }
}

static void compare_f32_q8(void) {
  demo_run_stats a, b;
  printf("\nComparando con temperatura 0: cada modelo elige siempre el token más probable.\n");
  if (!run_model(0, 0.0f, &a)) return;
  if (!run_model(1, 0.0f, &b)) return;
  double ta = tok_per_s(&a), tb = tok_per_s(&b);
  printf("\n================== float32 vs int8 ==================\n");
  printf("                      float32        int8      relación\n");
  printf("  pesos (MB)        %9.2f   %9.2f   %6.2fx menos\n", MB(a.file_bytes),
         MB(b.file_bytes), (double)a.file_bytes / b.file_bytes);
  printf("  PSRAM usada (MB)  %9.2f   %9.2f\n", MB(a.psram_used), MB(b.psram_used));
  printf("  tok/s             %9.1f   %9.1f   %6.2fx\n", ta, tb, ta > 0 ? tb / ta : 0.0);
  printf("  ms/token          %9.1f   %9.1f\n", ta > 0 ? 1000 / ta : 0, tb > 0 ? 1000 / tb : 0);
  printf("=====================================================\n");
  printf("Las historias deberían coincidir al principio y separarse después:\n");
  printf("el int8 no es el mismo modelo, es una aproximación muy cercana.\n");
}

static void handle_command(int c) {
  demo_run_stats st;
  char buf[128];
  switch (c) {
    case '1':
    case '2':
    case '3':
      run_model(c - '1', g_cfg.temperature, &st);
      break;
    case '4':
      try_f32_3m();
      break;
    case 'c':
    case 'C':
      compare_f32_q8();
      break;
    case 'p':
    case 'P':
      printf("prompt (Enter vacío = sin prompt): ");
      fflush(stdout);
      read_line(g_cfg.prompt, sizeof(g_cfg.prompt));
      break;
    case 't':
    case 'T':
      printf("temperatura (0 = greedy, 1 = normal): ");
      fflush(stdout);
      if (read_line(buf, sizeof(buf))) g_cfg.temperature = strtof(buf, NULL);
      if (g_cfg.temperature < 0) g_cfg.temperature = 0;
      break;
    case 'n':
    case 'N':
      printf("tokens máximos (1-512): ");
      fflush(stdout);
      if (read_line(buf, sizeof(buf))) g_cfg.steps = atoi(buf);
      if (g_cfg.steps < 1) g_cfg.steps = 1;
      if (g_cfg.steps > 512) g_cfg.steps = 512;
      break;
    case 's':
    case 'S':
      printf("semilla (0 = aleatoria): ");
      fflush(stdout);
      if (read_line(buf, sizeof(buf))) g_cfg.seed = strtoull(buf, NULL, 10);
      break;
    default:
      return;  // ignora Enter y teclas desconocidas sin redibujar
  }
  print_menu();
}

// ----------------------------------------------------------------------------

static void init_spiffs(void) {
  esp_vfs_spiffs_conf_t conf = {
      .base_path = "/spiffs",
      .partition_label = NULL,
      .max_files = 5,
      .format_if_mount_failed = false,  // no borrar los modelos por accidente
  };
  esp_err_t ret = esp_vfs_spiffs_register(&conf);
  if (ret != ESP_OK) {
    ESP_LOGE(TAG, "No se pudo montar SPIFFS (%s)", esp_err_to_name(ret));
    return;
  }
  size_t total = 0, used = 0;
  esp_spiffs_info(NULL, &total, &used);
  ESP_LOGI(TAG, "SPIFFS: %.2f MB usados de %.2f MB", MB(used), MB(total));
}

// En Arduino, el core ya define app_main(); el sketch llama a demo_main() desde setup().
#ifdef ARDUINO
void demo_main(void) {
#else
void app_main(void) {
#endif
  init_spiffs();
  if (heap_caps_get_total_size(MALLOC_CAP_SPIRAM) == 0) {
    ESP_LOGE(TAG, "No se detectó PSRAM. Revisa CONFIG_SPIRAM_MODE_OCT en menuconfig.");
  }
  print_menu();
  while (1) {
    handle_command(read_char());
  }
}
