# Los dos motores van en el mismo binario. llm.c y llm8.c NO se compilan
# directamente: los incluyen engine_f32.c y engine_q8.c con un prefijo
# para que sus funciones (forward, matmul, generate...) no choquen.
idf_component_register(SRCS "main.c" "engine_f32.c" "engine_q8.c"
                    INCLUDE_DIRS "."
                    PRIV_REQUIRES spiffs esp_timer)

spiffs_create_partition_image(storage ../spiffs_data FLASH_IN_PROJECT)
