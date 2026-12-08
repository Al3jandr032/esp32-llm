// Motor int8: llm8.c (pesos Q8_0, matmul con SIMD EE.VMULAS.S8) envuelto con prefijo q8_.

// Headers del sistema primero, para que los #define del prefijo no los toquen.
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "engine.h"

// El core de Arduino compila con -Os; el bucle de inferencia lo queremos con -O2.
#ifdef ARDUINO
#pragma GCC optimize("O2")
#endif

#define ENGINE_PREFIX q8_
#include "engine_prefix.h"

#include "llm8.c"

static void fill_config(demo_run_stats* st, const Config* c) {
  st->dim = c->dim;
  st->hidden_dim = c->hidden_dim;
  st->n_layers = c->n_layers;
  st->n_heads = c->n_heads;
  st->n_kv_heads = c->n_kv_heads;
  st->vocab_size = c->vocab_size;
  st->seq_len = c->seq_len;
}

bool engine_q8_peek(const char* model_path, demo_run_stats* st) {
  memset(st, 0, sizeof(*st));
  FILE* f = fopen(model_path, "rb");
  if (!f) return false;
  uint32_t magic = 0;
  int version = 0, group_size = 0;
  Config c;
  uint8_t shared = 0;
  bool ok = fread(&magic, 4, 1, f) == 1 && magic == 0x616b3432 &&
            fread(&version, 4, 1, f) == 1 && version == 2 &&
            fread(&c, sizeof(c), 1, f) == 1 && fread(&shared, 1, 1, f) == 1 &&
            fread(&group_size, 4, 1, f) == 1;
  if (ok) {
    fseek(f, 0, SEEK_END);
    st->file_bytes = ftell(f);
  }
  fclose(f);
  if (!ok) return false;
  fill_config(st, &c);
  st->group_size = group_size;
  st->n_params = demo_count_params(c.dim, c.hidden_dim, c.n_layers, c.n_heads,
                                   c.n_kv_heads, c.vocab_size, shared == 1);
  return true;
}

bool engine_q8_run(const char* model_path, const char* tokenizer_path,
                   const demo_gen_opts* opts, demo_token_cb cb, void* user_data,
                   demo_run_stats* st) {
  struct stat sb;
  if (stat(model_path, &sb) != 0 || stat(tokenizer_path, &sb) != 0) {
    ESP_LOGE(TAG, "No encuentro %s o %s en SPIFFS", model_path, tokenizer_path);
    return false;
  }
  memset(st, 0, sizeof(*st));
  size_t psram0 = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  size_t sram0 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);

  int64_t t0 = esp_timer_get_time();
  Transformer transformer;
  build_transformer(&transformer, (char*)model_path);
  Tokenizer tokenizer;
  build_tokenizer(&tokenizer, (char*)tokenizer_path, transformer.config.vocab_size);
  st->load_us = esp_timer_get_time() - t0;
  st->psram_used = psram0 - heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  st->sram_used = sram0 - heap_caps_get_free_size(MALLOC_CAP_INTERNAL);

  Config* c = &transformer.config;
  fill_config(st, c);
  st->group_size = GS;
  st->file_bytes = transformer.file_size;
  st->n_params = demo_count_params(
      c->dim, c->hidden_dim, c->n_layers, c->n_heads, c->n_kv_heads,
      c->vocab_size, transformer.weights.wcls == transformer.weights.q_tokens);

  int steps = opts->steps;
  if (steps <= 0 || steps > c->seq_len) steps = c->seq_len;

  Sampler sampler;
  build_sampler(&sampler, c->vocab_size, opts->temperature, opts->topp, opts->seed);
  generate(&transformer, &tokenizer, &sampler, (char*)opts->prompt, steps, NULL, 0,
           (token_cb_t)cb, user_data);
  st->tokens = g_last_gen.tokens;
  st->gen_us = g_last_gen.us;

  free_sampler(&sampler);
  free_tokenizer(&tokenizer);
  free_transformer(&transformer);
  return true;
}
