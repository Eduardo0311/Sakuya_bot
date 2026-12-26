import ollama

# Todos los parámetros disponibles para la API de Ollama (Endpoint /api/chat)
response = ollama.chat(
    model="qwen3.5", # El nombre del modelo que tienes descargado
    
    # Historial de conversación
    messages=[
        {"role": "system", "content": "Eres un asistente experto en programación."},
        {"role": "user", "content": "Explícame qué es la recursividad de manera breve."}
    ],
    
    # --- Parámetros Principales del Endpoint ---
    stream=False,          # True para recibir los tokens uno a uno, False para la respuesta completa
    format="json",         # Fuerza la salida a JSON (ej. "json" o una estructura JSON Schema)
    keep_alive="5m",       # Tiempo que el modelo se queda cargado en VRAM (ej. "5m", "1h", o -1 para no descargarlo)
    think=False,           # Control de razonamiento de Qwen: True, False o niveles ("low", "medium", "high", "max")
    
    # --- Parámetros Avanzados de Configuración (Deben ir dentro de 'options') ---
    options={
        # 1. Creatividad y Muestreo (Sampling)
        "temperature": 0.7,       # Controla la creatividad (0.0 = determinista/preciso, 2.0 = muy creativo)
        "top_p": 0.9,             # Nucleus sampling: limita el pool de tokens por probabilidad acumulada
        "top_k": 40,              # Limita el pool de tokens a los 'k' más probables
        "seed": 42,               # Semilla aleatoria para obtener respuestas idénticas/reproducibles
        
        # 2. Contexto y Límites de Memoria
        "num_ctx": 4096,          # Tamaño de la ventana de contexto en tokens (por defecto 4096)
        "num_predict": -1,        # Cantidad máxima de tokens a generar (-1 = infinito, -2 = llenar contexto)
        "num_batch": 512,         # Tamaño del lote para procesamiento de prompts
        
        # 3. Penalizaciones de Repetición
        "repeat_penalty": 1.1,    # Penaliza la repetición de palabras (1.0 = desactivado, >1.0 = reduce repetición)
        "repeat_last_n": 64,      # Cuántos tokens hacia atrás mirar para aplicar la penalización (0 = deshabilitado)
        "presence_penalty": 0.0,  # Penaliza tokens basados en si ya aparecieron en el texto (fomenta nuevos temas)
        "frequency_penalty": 0.0, # Penaliza tokens basados en su frecuencia (reduce el uso excesivo de ciertas palabras)
        
        # 4. Secuencias de Parada y Fin de Respuesta
        "stop": ["\n", "USER:"],  # Lista de strings que detendrán la generación si el modelo las escribe
        
        # 5. Rendimiento de Hardware (Avanzado)
        "num_thread": 8,          # Fuerza el número de hilos de CPU a utilizar (Ollama suele auto-detectarlo)
        "num_gpu": 1,             # Número de GPUs a utilizar (0 para usar solo CPU)
        "main_gpu": 0,            # Qué GPU usar como principal en sistemas multi-GPU
        "f16_kv": True,           # Utiliza precisión float16 para el caché de claves/valores
        "low_vram": False,        # Optimiza el uso de memoria sacrificando velocidad si tienes poca VRAM
        "vocab_only": False,      # Carga únicamente el vocabulario y no los pesos (para pruebas de tokenización)
        "use_mmap": True,         # Mapea el modelo en memoria para cargas mucho más rápidas
        "use_mlock": False,       # Bloquea el modelo en RAM física para evitar que el sistema lo envíe al disco (swap)
        "embedding_only": False,  # Configura el modelo para actuar exclusivamente generando vectores (embeddings)
    }
)

# Cómo acceder a la respuesta de Qwen
print(response['message']['content'])