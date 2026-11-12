// Interfaz común a los dos motores de inferencia (float32 e int8).
//
// llm.c y llm8.c vienen de llama2.c y declaran las mismas funciones globales
// (forward, matmul, generate...). Para poder enlazar los dos en un mismo
// firmware, cada uno se compila dentro de su propio wrapper (engine_f32.c,
// engine_q8.c) que renombra sus símbolos con un prefijo. main.c solo ve esto.

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef void (*demo_token_cb)(const char* piece, void* user_data);

typedef struct {
  const char* prompt;
  float temperature;  // 0 = greedy (determinista)
  float topp;
  int steps;          // tokens máximos, incluido el prompt
  unsigned long long seed;
} demo_gen_opts;

typedef struct {
  // arquitectura
  int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
  int group_size;  // 0 en float32
  long long n_params;
  // memoria
  size_t file_bytes;    // bytes de pesos que se leen en cada token (≈ archivo)
  size_t psram_used;    // PSRAM ocupada después de cargar
  size_t sram_used;     // RAM interna ocupada después de cargar
  // tiempos
  int64_t load_us;
  int tokens;           // tokens procesados (sin contar el primero)
  int64_t gen_us;
} demo_run_stats;

// Cargan el modelo, generan y liberan todo. false si el archivo no existe o no cabe.
bool engine_f32_run(const char* model_path, const char* tokenizer_path,
                    const demo_gen_opts* opts, demo_token_cb cb, void* user_data,
                    demo_run_stats* stats);
bool engine_q8_run(const char* model_path, const char* tokenizer_path,
                   const demo_gen_opts* opts, demo_token_cb cb, void* user_data,
                   demo_run_stats* stats);

// Lee solo el header de un checkpoint int8 (sin cargar los pesos).
bool engine_q8_peek(const char* model_path, demo_run_stats* stats);

long long demo_count_params(int dim, int hidden_dim, int n_layers, int n_heads,
                            int n_kv_heads, int vocab_size, bool shared_classifier);
