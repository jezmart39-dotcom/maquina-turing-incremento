# Simulador y Graficador de Máquina de Turing (Proyecto No. 4: Incremento Binario $n + 1$)

Proyecto en **Python 3** que simula paso a paso una Máquina de Turing determinista para el incremento de un número binario ($n + 1$), leyendo su definición formal desde archivos `.txt` y generando automáticamente un reporte visual paso a paso en formato **PDF** usando únicamente `matplotlib`.

---

## Estructura del Proyecto

```text
MaquinaDeTuring/
├── simulador_mt.py          # Código principal: parser, motor de simulación y graficador PDF
├── requirements.txt         # Dependencia única (matplotlib)
├── README.md                # Instrucciones de uso
├── casos/                   # Archivos de entrada con la estructura de 7 renglones
│   ├── caso_a.txt           # Caso A: $10011 -> $10100 (12 pasos)
│   ├── caso_b.txt           # Caso B: $11111 -> $100000 (24 pasos)
│   └── caso_c.txt           # Caso C: $10110 -> $10111 (12 pasos)
└── salida/                  # PDFs generados automáticamente
    ├── Simulacion_Caso_A.pdf
    ├── Simulacion_Caso_B.pdf
    └── Simulacion_Caso_C.pdf
```

---

## Instalación de Dependencias

```bash
pip install -r requirements.txt
```

---

## Ejecución

### 1. Menú Interactivo en Consola
Ejecuta el script sin argumentos para abrir el menú interactivo:

```bash
python3 simulador_mt.py
```

Opciones del menú:
- `[1]` Ejecutar **Caso A** (`casos/caso_a.txt` $\rightarrow$ `salida/Simulacion_Caso_A.pdf`)
- `[2]` Ejecutar **Caso B** (`casos/caso_b.txt` $\rightarrow$ `salida/Simulacion_Caso_B.pdf`)
- `[3]` Ejecutar **Caso C** (`casos/caso_c.txt` $\rightarrow$ `salida/Simulacion_Caso_C.pdf`)
- `[4]` Ejecutar **TODOS los casos** de una sola vez
- `[5]` Cargar cualquier otro archivo `.txt` personalizado

### 2. Ejecución Directa por Línea de Comandos (CLI)
También puedes ejecutar casos específicos o todos directamente desde la terminal:

```bash
# Ejecutar todos los casos (A, B y C) y generar los 3 PDFs:
python3 simulador_mt.py --todos

# Ejecutar un caso específico (a, b o c):
python3 simulador_mt.py --caso a

# Ejecutar un archivo .txt personalizado (con o sin cadena en el renglón 7):
python3 simulador_mt.py --archivo casos/caso_a.txt
```

---

## Formato del Archivo `.txt` de Entrada

1. **Renglón 1:** Estados identificando `START` y `HALT` (`q0(START), q1, q2, q3, q4, qf(HALT)`)
2. **Renglón 2:** Alfabeto de entrada $\Sigma$ (`0, 1, $`)
3. **Renglón 3:** Alfabeto de la cinta $\Gamma$ (`0, 1, $, Δ`)
4. **Renglón 4:** Estado inicial (`q0`)
5. **Renglón 5:** Estado de aceptación/paro (`qf`)
6. **Renglón 6:** Transiciones separadas por `;` en formato `origen,lee/escribe,movimiento->destino`
7. **Renglón 7 (opcional):** Cadena inicial en la cinta (ej. `$10011`). Si se omite, el programa la solicita interactivamente por consola.
