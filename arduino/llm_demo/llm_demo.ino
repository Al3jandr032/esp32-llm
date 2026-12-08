// Demo de cuantización para Arduino IDE (core esp32 3.x).
//
// El código real vive en ../../main (el mismo que compila ESP-IDF).
// Antes de abrir este sketch corre:   tools/arduino_sync.sh
// que copia aquí main/*.c, main/*.h y partitions.csv.
//
// Herramientas → Placa "ESP32S3 Dev Module", PSRAM "OPI PSRAM",
// Flash Size "16MB (128Mb)", USB CDC On Boot "Disabled", Upload Speed 921600.
// La tabla de particiones la toma de partitions.csv en esta carpeta.
// Los modelos se suben aparte con tools/arduino_flash_models.sh.

extern "C" {
void demo_main(void);
int demo_platform_getc(void);
}

// Sustituye al getchar() de ESP-IDF: con Serial.begin() el driver de UART
// se queda con los bytes que llegan, así que hay que leerlos por aquí.
int demo_platform_getc(void) { return Serial.read(); }  // -1 si no hay nada

void setup() {
  Serial.begin(115200);
  delay(500);
  demo_main();  // no regresa: es el menú
}

void loop() {}
