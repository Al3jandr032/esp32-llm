// Renombra los símbolos globales de llm.c / llm8.c con ENGINE_PREFIX
// para que los dos motores convivan en el mismo binario.
// Se incluye DESPUÉS de los headers del sistema y ANTES de llm.c / llm8.c.

#ifndef ENGINE_PREFIX
#error "define ENGINE_PREFIX antes de incluir engine_prefix.h"
#endif

#define EP_CAT2(a, b) a##b
#define EP_CAT(a, b) EP_CAT2(a, b)
#define EP(name) EP_CAT(ENGINE_PREFIX, name)

// comunes a los dos motores
#define malloc_run_state EP(malloc_run_state)
#define free_run_state EP(free_run_state)
#define memory_map_weights EP(memory_map_weights)
#define read_checkpoint EP(read_checkpoint)
#define build_transformer EP(build_transformer)
#define free_transformer EP(free_transformer)
#define rmsnorm EP(rmsnorm)
#define softmax EP(softmax)
#define matmul EP(matmul)
#define forward EP(forward)
#define compare_tokens EP(compare_tokens)
#define build_tokenizer EP(build_tokenizer)
#define free_tokenizer EP(free_tokenizer)
#define decode EP(decode)
#define str_lookup EP(str_lookup)
#define encode EP(encode)
#define sample_argmax EP(sample_argmax)
#define sample_mult EP(sample_mult)
#define compare EP(compare)
#define sample_topp EP(sample_topp)
#define build_sampler EP(build_sampler)
#define free_sampler EP(free_sampler)
#define random_u32 EP(random_u32)
#define random_f32 EP(random_f32)
#define sample EP(sample)
#define time_in_ms EP(time_in_ms)
#define generate EP(generate)

// solo del motor int8
#define GS EP(GS)
#define dequantize EP(dequantize)
#define quantize EP(quantize)
#define init_quantized_tensors EP(init_quantized_tensors)
