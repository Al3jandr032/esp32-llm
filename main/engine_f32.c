// Motor float32: llm.c (pesos float32, matmul con esp-dsp) envuelto con prefijo f32_.

// Headers del sistema primero, para que los #define del prefijo no los toquen.
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "esp_dsp.h"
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

#define ENGINE_PREFIX f32_
#include "engine_prefix.h"

#include "llm.c"

bool engine_f32_run(const char* model_path, const char* tokenizer_path,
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
  st->dim = c->dim;
  st->hidden_dim = c->hidden_dim;
  st->n_layers = c->n_layers;
  st->n_heads = c->n_heads;
  st->n_kv_heads = c->n_kv_heads;
  st->vocab_size = c->vocab_size;
  st->seq_len = c->seq_len;
  st->group_size = 0;
  st->file_bytes = transformer.file_size;
  st->n_params = demo_count_params(
      c->dim, c->hidden_dim, c->n_layers, c->n_heads, c->n_kv_heads,
      c->vocab_size,
      transformer.weights.wcls == transformer.weights.token_embedding_table);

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

long long demo_count_params(int dim, int hidden_dim, int n_layers, int n_heads,
                            int n_kv_heads, int vocab_size, bool shared_classifier) {
  long long kv_dim = (long long)dim * n_kv_heads / n_heads;
  long long per_layer = 2LL * dim * dim + 2LL * dim * kv_dim +
                        3LL * dim * hidden_dim + 2LL * dim;
  long long total = (long long)vocab_size * dim + n_layers * per_layer + dim;
  if (!shared_classifier) total += (long long)vocab_size * dim;
  return total;
}
