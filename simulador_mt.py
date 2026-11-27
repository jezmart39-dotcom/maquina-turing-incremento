#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
PROYECTO NO. 4: SIMULADOR Y GRAFICADOR DE MÁQUINA DE TURING (INCREMENTO BINARIO)
Teoría de la Computación — Universidad Autónoma de Querétaro (UAQ)
===============================================================================
Descripción:
    Simulador determinista paso a paso para la Máquina de Turing que calcula
    el incremento binario (n + 1). Lee la definición formal M = (Q, Σ, Γ, δ, q0, qf)
    desde un archivo .txt con la estructura oficial de 7 renglones, muestra en
    consola la tabla detallada de ejecución y genera automáticamente un documento
    PDF horizontal (landscape) paso a paso y con diagrama de cobertura final
    utilizando únicamente matplotlib.
===============================================================================
"""

import os
import sys
import re
import argparse
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

# Configurar directorio de caché de Matplotlib en una ruta escribible antes de importar
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache_mt")

import matplotlib
matplotlib.use("Agg")  # Backend sin ventana para generación rápida y confiable de PDFs
import matplotlib.pyplot as plt

# Desactivar el parser matemático de Matplotlib para que el símbolo '$' de la cinta
# se muestre siempre literalmente como '$' y nunca se interprete como delimitador LaTeX
plt.rcParams["text.parse_math"] = False
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Polygon
from matplotlib.path import Path


# =============================================================================
# 1. ESTRUCTURAS DE DATOS DE LA MÁQUINA DE TURING
# =============================================================================

@dataclass(frozen=True)
class Transicion:
    """Representa una regla de transición δ(origen, lee) = (destino, escribe, movimiento)."""
    origen: str
    lee: str
    escribe: str
    movimiento: str  # 'R' (derecha), 'L' (izquierda), 'S' (stay / sin movimiento)
    destino: str

    @property
    def etiqueta(self) -> str:
        """Formato corto académico para el diagrama: 'lee / escribe, Mov'."""
        return f"{self.lee} / {self.escribe}, {self.movimiento}"

    @property
    def sobrescribe(self) -> bool:
        """Indica si la transición modifica el símbolo previamente escrito en la cinta."""
        return self.lee != self.escribe


@dataclass
class PasoSimulacion:
    """Almacena toda la información de un paso individual de ejecución."""
    numero_paso: int
    estado_actual: str
    estado_siguiente: str
    simbolo_leido: str
    simbolo_escrito: str
    movimiento: str
    sobrescribe: bool
    cinta_antes: List[str]
    cinta_despues: List[str]
    cabezal_antes: int
    cabezal_despues: int
    transicion: Transicion

    @property
    def texto_sobrescritura_consola(self) -> str:
        if self.sobrescribe:
            return f"SÍ: {self.simbolo_leido} -> {self.simbolo_escrito}"
        return f"NO (se mantiene '{self.simbolo_leido}')"

    @property
    def texto_sobrescritura_pdf(self) -> str:
        if self.sobrescribe:
            return f"SÍ: cambió '{self.simbolo_leido}' por '{self.simbolo_escrito}'"
        return f"NO: mantuvo '{self.simbolo_leido}'"


@dataclass
class DefinicionMT:
    """Contiene la definición formal de la Máquina de Turing leída del archivo .txt."""
    ruta_archivo: str
    estados: List[str]
    etiquetas_estados: Dict[str, str]  # ej. {'q0': 'START', 'qf': 'HALT'}
    alfabeto_entrada: List[str]
    alfabeto_cinta: List[str]
    estado_inicial: str
    estado_aceptacion: str
    transiciones: Dict[Tuple[str, str], Transicion]
    lista_transiciones: List[Transicion]
    simbolo_blanco: str = "Δ"
    cadena_inicial: Optional[str] = None


@dataclass
class ResultadoSimulacion:
    """Resultado completo tras ejecutar la Máquina de Turing sobre una cadena."""
    nombre_caso: str
    definicion: DefinicionMT
    cadena_entrada: str
    cadena_salida: str
    cinta_inicial: List[str]
    cinta_final: List[str]
    cabezal_final: int
    estado_final: str
    aceptado: bool
    cabezal_en_inicio: bool
    pasos: List[PasoSimulacion] = field(default_factory=list)

    @property
    def total_pasos(self) -> int:
        """
        Retorna el índice del último paso ejecutado (Paso 0 .. Paso N -> N pasos).
        En Caso A ($10011) es 12, en Caso B ($11111) es 24, en Caso C ($10110) es 12.
        """
        return max(0, len(self.pasos) - 1)

    @property
    def total_sobrescrituras(self) -> int:
        """Número total de veces que el cabezal cambió un símbolo por otro distinto."""
        return sum(1 for p in self.pasos if p.sobrescribe)


# =============================================================================
# 2. PARSER DE ARCHIVOS .TXT (ESTRUCTURA DE 7 RENGLONES)
# =============================================================================

def normalizar_simbolo_blanco(simbolo: str, blanco_oficial: str = "Δ") -> str:
    """
    Convierte representaciones alternativas del símbolo blanco ('_', 'B')
    al símbolo blanco oficial 'Δ' sin afectar la codificación UTF-8.
    """
    s = simbolo.strip()
    if s in ("_", "B", "Δ"):
        return blanco_oficial
    return s


def leer_archivo_mt(ruta_txt: str) -> DefinicionMT:
    """
    Lee y valida un archivo .txt con la estructura obligatoria de 6 o 7 renglones:
      Renglón 1: Estados identificando START y HALT
      Renglón 2: Alfabeto de entrada (Σ)
      Renglón 3: Alfabeto de la cinta (Γ)
      Renglón 4: Estado inicial
      Renglón 5: Estado de aceptación (HALT)
      Renglón 6: Funciones de transición separadas por ';'
      Renglón 7 (opcional): Cadena de entrada inicial en la cinta
    """
    if not os.path.isfile(ruta_txt):
        raise FileNotFoundError(f"No se encontró el archivo de entrada: {ruta_txt}")

    with open(ruta_txt, "r", encoding="utf-8") as f:
        # Filtramos líneas completamente vacías al final, conservando el orden
        renglones = [linea.strip() for linea in f.readlines() if linea.strip()]

    if len(renglones) < 6:
        raise ValueError(
            f"El archivo '{ruta_txt}' tiene {len(renglones)} renglones, "
            "pero se requieren al menos 6 renglones obligatorios."
        )

    # Renglón 1: Estados (ej. q0(START), q1, q2, q3, q4, qf(HALT))
    estados: List[str] = []
    etiquetas_estados: Dict[str, str] = {}
    for item in renglones[0].split(","):
        item = item.strip()
        m = re.match(r"^([a-zA-Z0-9_]+)\s*(?:\(([^)]+)\))?$", item)
        if m:
            nombre_estado = m.group(1).strip()
            etiqueta = m.group(2).strip() if m.group(2) else ""
            estados.append(nombre_estado)
            if etiqueta:
                etiquetas_estados[nombre_estado] = etiqueta
        elif item:
            estados.append(item)

    # Renglón 2: Alfabeto de entrada (Σ)
    alfabeto_entrada = [s.strip() for s in renglones[1].split(",") if s.strip()]

    # Renglón 3: Alfabeto de la cinta (Γ)
    simbolo_blanco = "Δ"
    alfabeto_cinta = [
        normalizar_simbolo_blanco(s, simbolo_blanco)
        for s in renglones[2].split(",")
        if s.strip()
    ]

    # Renglón 4: Estado inicial
    estado_inicial = re.sub(r"\(.*?\)", "", renglones[3]).strip()

    # Renglón 5: Estado de aceptación (HALT)
    estado_aceptacion = re.sub(r"\(.*?\)", "", renglones[4]).strip()

    # Renglón 6: Funciones de transición (origen,lee/escribe,movimiento->destino)
    transiciones: Dict[Tuple[str, str], Transicion] = {}
    lista_transiciones: List[Transicion] = []
    patron_trans = re.compile(
        r"^([a-zA-Z0-9_]+)\s*,\s*(.+?)\s*/\s*(.+?)\s*,\s*([RLS])\s*->\s*([a-zA-Z0-9_]+)$"
    )

    for bloque in renglones[5].split(";"):
        bloque = bloque.strip()
        if not bloque:
            continue
        m = patron_trans.match(bloque)
        if not m:
            raise ValueError(
                f"Formato de transición inválido: '{bloque}'. "
                "Se esperaba 'origen,lee/escribe,movimiento->destino'."
            )
        origen = m.group(1).strip()
        lee = normalizar_simbolo_blanco(m.group(2), simbolo_blanco)
        escribe = normalizar_simbolo_blanco(m.group(3), simbolo_blanco)
        movimiento = m.group(4).strip().upper()
        destino = m.group(5).strip()

        t = Transicion(
            origen=origen,
            lee=lee,
            escribe=escribe,
            movimiento=movimiento,
            destino=destino,
        )
        transiciones[(origen, lee)] = t
        lista_transiciones.append(t)

    # Renglón 7 (opcional): Cadena inicial en la cinta
    cadena_inicial: Optional[str] = None
    if len(renglones) >= 7 and renglones[6]:
        cadena_raw = renglones[6].strip()
        cadena_norm = "".join(
            normalizar_simbolo_blanco(ch, simbolo_blanco) for ch in cadena_raw
        )
        if not cadena_norm.startswith("$"):
            cadena_norm = "$" + cadena_norm
        cadena_inicial = cadena_norm

    return DefinicionMT(
        ruta_archivo=ruta_txt,
        estados=estados,
        etiquetas_estados=etiquetas_estados,
        alfabeto_entrada=alfabeto_entrada,
        alfabeto_cinta=alfabeto_cinta,
        estado_inicial=estado_inicial,
        estado_aceptacion=estado_aceptacion,
        transiciones=transiciones,
        lista_transiciones=lista_transiciones,
        simbolo_blanco=simbolo_blanco,
        cadena_inicial=cadena_inicial,
    )


# =============================================================================
# 3. MOTOR DE SIMULACIÓN PASO A PASO Y SALIDA EN CONSOLA
# =============================================================================

def formatear_cinta_consola(cinta: List[str], posicion_cabezal: int) -> str:
    """
    Devuelve la representación textual de la cinta marcando con corchetes [ ]
    el símbolo actualmente bajo el cabezal (ej. '$ 1 0 [0] 0 0 Δ').
    Muestra hasta al menos un símbolo blanco Δ al final para claridad.
    """
    ultimo_no_blanco = 0
    for idx, s in enumerate(cinta):
        if s != "Δ":
            ultimo_no_blanco = idx
    limite_mostrar = max(ultimo_no_blanco + 1, posicion_cabezal)
    limite_mostrar = min(limite_mostrar, len(cinta) - 1)

    tokens = []
    for idx in range(limite_mostrar + 1):
        simbolo = cinta[idx]
        if idx == posicion_cabezal:
            tokens.append(f"[{simbolo}]")
        else:
            tokens.append(simbolo)
    return " ".join(tokens)


def extraer_cadena_util(cinta: List[str]) -> str:
    """Extrae el contenido no blanco de la cinta (ej. '$10100')."""
    simbolos = [s for s in cinta if s != "Δ"]
    return "".join(simbolos)


def simular_maquina_turing(
    definicion: DefinicionMT,
    cadena_entrada: Optional[str] = None,
    nombre_caso: str = "Caso Personalizado",
    max_pasos: int = 500,
) -> ResultadoSimulacion:
    """
    Ejecuta paso a paso la Máquina de Turing sobre la cadena de entrada dada.
    Garantiza al menos dos símbolos blancos ('Δ') a la derecha en la cinta.
    """
    if cadena_entrada is None:
        cadena_entrada = definicion.cadena_inicial

    if not cadena_entrada:
        cadena_usuario = input(
            "\n[?] El archivo no incluye el Renglón 7. "
            "Ingresa la cadena binaria inicial (ej. $10011 o 10011): "
        ).strip()
        if not cadena_usuario:
            raise ValueError("La cadena de entrada no puede estar vacía.")
        cadena_entrada = "".join(
            normalizar_simbolo_blanco(c, definicion.simbolo_blanco)
            for c in cadena_usuario
        )

    if not cadena_entrada.startswith("$"):
        cadena_entrada = "$" + cadena_entrada

    # Validación de símbolos respecto al alfabeto
    for ch in cadena_entrada:
        if ch not in definicion.alfabeto_cinta:
            raise ValueError(
                f"El símbolo '{ch}' de la cadena '{cadena_entrada}' no pertenece "
                f"al alfabeto de la cinta Γ = {definicion.alfabeto_cinta}."
            )

    # Inicializar cinta con al menos 3 celdas blancas Δ a la derecha
    # (para que incluso si se usa un Δ en el acarreo como en $11111 -> $100000,
    # siempre queden al menos 2 celdas Δ visibles a la derecha).
    blanco = definicion.simbolo_blanco
    cinta: List[str] = list(cadena_entrada) + [blanco, blanco, blanco]
    cinta_inicial = list(cinta)

    estado_actual = definicion.estado_inicial
    cabezal = 0
    pasos: List[PasoSimulacion] = []
    num_paso = 0

    while estado_actual != definicion.estado_aceptacion and num_paso < max_pasos:
        # Asegurar que siempre existan al menos 2 blancos Δ a la derecha
        while len(cinta) < cabezal + 3 or cinta[-1] != blanco or cinta[-2] != blanco:
            cinta.append(blanco)

        simbolo_leido = cinta[cabezal]
        clave = (estado_actual, simbolo_leido)
        if clave not in definicion.transiciones:
            raise RuntimeError(
                f"Transición no definida para δ({estado_actual}, '{simbolo_leido}') "
                f"en el Paso {num_paso} (cabezal en posición {cabezal})."
            )

        trans = definicion.transiciones[clave]
        cinta_antes = list(cinta)
        cabezal_antes = cabezal

        # 1. Escribir símbolo en la celda actual
        cinta[cabezal] = trans.escribe

        # 2. Mover cabezal según convención R, L, S
        if trans.movimiento == "R":
            cabezal += 1
        elif trans.movimiento == "L":
            cabezal = max(0, cabezal - 1)
        elif trans.movimiento == "S":
            pass

        # Asegurar al menos dos Δ al final tras la escritura
        while cinta[-1] != blanco or cinta[-2] != blanco:
            cinta.append(blanco)

        cinta_despues = list(cinta)
        estado_siguiente = trans.destino

        pasos.append(
            PasoSimulacion(
                numero_paso=num_paso,
                estado_actual=estado_actual,
                estado_siguiente=estado_siguiente,
                simbolo_leido=simbolo_leido,
                simbolo_escrito=trans.escribe,
                movimiento=trans.movimiento,
                sobrescribe=trans.sobrescribe,
                cinta_antes=cinta_antes,
                cinta_despues=cinta_despues,
                cabezal_antes=cabezal_antes,
                cabezal_despues=cabezal,
                transicion=trans,
            )
        )

        estado_actual = estado_siguiente
        num_paso += 1

    # Recortar blancos sobrantes dejando exactamente 2 celdas Δ al final para visualización limpia
    ultimo_no_blanco = 0
    for idx, s in enumerate(cinta):
        if s != blanco:
            ultimo_no_blanco = idx
    longitud_fija = ultimo_no_blanco + 3  # contenido + 2 blancos Δ

    def ajustar_longitud(lista_cinta: List[str]) -> List[str]:
        if len(lista_cinta) >= longitud_fija:
            return lista_cinta[:longitud_fija]
        return lista_cinta + [blanco] * (longitud_fija - len(lista_cinta))

    cinta_inicial = ajustar_longitud(cinta_inicial)
    cinta_final = ajustar_longitud(cinta)
    for p in pasos:
        p.cinta_antes = ajustar_longitud(p.cinta_antes)
        p.cinta_despues = ajustar_longitud(p.cinta_despues)

    aceptado = estado_actual == definicion.estado_aceptacion
    cabezal_en_inicio = (cabezal == 0 and cinta_final[cabezal] == "$")
    cadena_salida = extraer_cadena_util(cinta_final)

    return ResultadoSimulacion(
        nombre_caso=nombre_caso,
        definicion=definicion,
        cadena_entrada=cadena_entrada,
        cadena_salida=cadena_salida,
        cinta_inicial=cinta_inicial,
        cinta_final=cinta_final,
        cabezal_final=cabezal,
        estado_final=estado_actual,
        aceptado=aceptado,
        cabezal_en_inicio=cabezal_en_inicio,
        pasos=pasos,
    )


def imprimir_tabla_consola(resultado: ResultadoSimulacion) -> None:
    """
    Muestra en consola la tabla alineada paso a paso y el resumen final validado.
    """
    sep = "=" * 112
    sub = "-" * 112
    print(f"\n{sep}")
    print(
        f"  SIMULACIÓN DE MÁQUINA DE TURING — {resultado.nombre_caso.upper()} "
        f"| Entrada: {resultado.cadena_entrada}"
    )
    print(f"  Archivo: {resultado.definicion.ruta_archivo}")
    print(sep)

    cinta_init_str = formatear_cinta_consola(resultado.cinta_inicial, 0)
    print(
        f"  Configuración Inicial : Estado = {resultado.definicion.estado_inicial} (START) "
        f"| Cinta = {cinta_init_str}"
    )
    print(sub)
    encabezado = (
        f"  {'Paso':<8} | {'Est. Act.':<9} | {'Lee':<4} | {'Esc.':<4} | "
        f"{'¿Sobrescribe?':<21} | {'Mov.':<4} | {'Est. Sig.':<9} | "
        f"{'Cinta Resultante (Cabezal en [ ])'}"
    )
    print(encabezado)
    print(sub)

    for p in resultado.pasos:
        cinta_txt = formatear_cinta_consola(p.cinta_despues, p.cabezal_despues)
        est_sig_lbl = (
            f"{p.estado_siguiente}(HALT)"
            if p.estado_siguiente == resultado.definicion.estado_aceptacion
            else p.estado_siguiente
        )
        print(
            f"  {'Paso ' + str(p.numero_paso):<8} | "
            f"{p.estado_actual:<9} | "
            f"{p.simbolo_leido:^4} | "
            f"{p.simbolo_escrito:^4} | "
            f"{p.texto_sobrescritura_consola:<21} | "
            f"{p.movimiento:^4} | "
            f"{est_sig_lbl:<9} | "
            f"{cinta_txt}"
        )

    print(sep)
    # Conversión decimal informativa si es binario tras '$'
    bin_in = resultado.cadena_entrada.lstrip("$")
    bin_out = resultado.cadena_salida.lstrip("$")
    info_decimal = ""
    if bin_in.isdigit() and bin_out.isdigit():
        info_decimal = f"  ({int(bin_in, 2)} + 1 = {int(bin_out, 2)} en base 10)"

    estado_str = (
        f"ACEPTADO / HALT (Estado '{resultado.estado_final}')"
        if resultado.aceptado
        else f"DETENIDO SIN ACEPTACIÓN (Estado '{resultado.estado_final}')"
    )
    validacion_cabezal = (
        "SÍ (Cabezal en '$' [índice 0])"
        if resultado.cabezal_en_inicio
        else f"NO (Cabezal en índice {resultado.cabezal_final})"
    )

    print("  RESUMEN FINAL DE EJECUCIÓN:")
    print(f"    • Transformación (Entrada -> Salida) : {resultado.cadena_entrada} -> {resultado.cadena_salida}{info_decimal}")
    print(f"    • Total de pasos hasta HALT          : {resultado.total_pasos} pasos (Paso 0 a Paso {resultado.total_pasos})")
    print(f"    • Total de sobrescrituras en cinta   : {resultado.total_sobrescrituras} modificaciones")
    print(f"    • Validación de cabezal en '$'       : {validacion_cabezal}")
    print(f"    • Estado final de la máquina         : {estado_str}")
    print(f"{sep}\n")


# =============================================================================
# 4. GRAFICADOR VISUAL Y GENERADOR DE PDF CON MATPLOTLIB
# =============================================================================

# Coordenadas exactas en pulgadas (lienzo horizontal de 11.0 x 7.5 pulgadas)
# Disposición en cuadrícula limpia (NO circular):
#   Fila superior: START --> (q0) --> (q1) --> (q2) --> ((qf))
#   Fila inferior:           (q3) debajo de q1, (q4) debajo de q2
COORDENADAS_ESTADOS: Dict[str, Tuple[float, float]] = {
    "q0": (2.25, 4.40),
    "q1": (4.65, 4.40),
    "q2": (7.05, 4.40),
    "qf": (9.45, 4.40),
    "q3": (4.65, 3.08),
    "q4": (7.05, 3.08),
}

RADIO_ESTADO = 0.33


def _dibujar_arco_bucle(
    ax: plt.Axes,
    centro: Tuple[float, float],
    orientacion: str,
    color: str,
    grosor: float,
    zorder: int = 3,
) -> None:
    """
    Dibuja un bucle limpio (self-loop) arriba o abajo de un estado utilizando
    una curva de Bézier cúbica suave que inicia y termina en el borde del círculo.
    """
    cx, cy = centro
    signo = 1.0 if orientacion == "arriba" else -1.0

    # Puntos de inicio y fin sobre la circunferencia del nodo (ángulos ~122° y ~58°)
    p0 = (cx - 0.175, cy + signo * 0.28)
    p1 = (cx - 0.34, cy + signo * 0.69)
    p2 = (cx + 0.34, cy + signo * 0.69)
    p3 = (cx + 0.175, cy + signo * 0.28)

    vertices = [p0, p1, p2, p3]
    codigos = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
    ruta_bezier = Path(vertices, codigos)

    flecha = FancyArrowPatch(
        path=ruta_bezier,
        arrowstyle="-|>",
        mutation_scale=12.5 if grosor > 1.8 else 10.5,
        lw=grosor,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(flecha)


def _dibujar_flecha_recta(
    ax: plt.Axes,
    p_origen: Tuple[float, float],
    p_destino: Tuple[float, float],
    color: str,
    grosor: float,
    radio_origen: float = RADIO_ESTADO,
    radio_destino: float = RADIO_ESTADO,
    zorder: int = 3,
) -> None:
    """
    Dibuja una flecha recta entre dos estados recortando exactamente el radio
    de los círculos de origen y destino para que la punta toque el borde exterior.
    """
    import math
    dx = p_destino[0] - p_origen[0]
    dy = p_destino[1] - p_origen[1]
    dist = math.hypot(dx, dy)
    if dist == 0:
        return
    ux, uy = dx / dist, dy / dist

    inicio = (p_origen[0] + ux * radio_origen, p_origen[1] + uy * radio_origen)
    fin = (p_destino[0] - ux * (radio_destino + 0.02), p_destino[1] - uy * (radio_destino + 0.02))

    flecha = FancyArrowPatch(
        posA=inicio,
        posB=fin,
        arrowstyle="-|>",
        mutation_scale=13.5 if grosor > 1.8 else 11.0,
        lw=grosor,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(flecha)


def dibujar_diagrama_automata(
    ax: plt.Axes,
    definicion: DefinicionMT,
    estado_actual: Optional[str] = None,
    estado_siguiente: Optional[str] = None,
    transicion_activa: Optional[Transicion] = None,
    estados_usados: Optional[Set[str]] = None,
    transiciones_usadas: Optional[Dict[Tuple[str, str], int]] = None,
    modo_resumen: bool = False,
) -> None:
    """
    Renderiza el diagrama completo de la Máquina de Turing en el bloque central
    de la página respetando la cuadrícula exacta del reporte.
    """
    # Panel contenedor del diagrama del autómata
    panel = FancyBboxPatch(
        (0.35, 2.25),
        10.30,
        3.78,
        boxstyle="round,pad=0.06,rounding_size=0.10",
        facecolor="#FFFFFF",
        edgecolor="#CFD8DC",
        linewidth=1.2,
        zorder=1,
    )
    ax.add_patch(panel)

    titulo_panel = (
        "DIAGRAMA DE COBERTURA DEL AUTÓMATA (RECORRIDO ACUMULADO)"
        if modo_resumen
        else "DIAGRAMA DEL AUTÓMATA — ESTADO Y TRANSICIÓN ACTIVA"
    )
    ax.text(
        0.55,
        5.84,
        titulo_panel,
        fontsize=8.5,
        fontweight="bold",
        color="#37474F",
        va="center",
        ha="left",
        zorder=5,
    )

    # Leyenda compacta en la esquina superior derecha del panel del autómata
    if not modo_resumen:
        leyenda_items = [
            ("#0D47A1", "#BBDEFB", "Estado actual"),
            ("#2E7D32", "#C8E6C9", "Estado siguiente"),
            ("#D32F2F", "#FFEBEE", "Transición activa"),
            ("#B0BEC5", "#F5F7F8", "Inactivo"),
        ]
    else:
        leyenda_items = [
            ("#0D47A1", "#BBDEFB", "Estado / Transición utilizada"),
            ("#B0BEC5", "#F5F7F8", "No utilizada en este caso"),
        ]

    lx = 10.45
    for borde_c, fondo_c, texto_l in reversed(leyenda_items):
        ancho_txt = len(texto_l) * 0.068 + 0.30
        lx -= ancho_txt
        muestra = FancyBboxPatch(
            (lx, 5.75),
            0.16,
            0.16,
            boxstyle="round,pad=0.01,rounding_size=0.03",
            facecolor=fondo_c,
            edgecolor=borde_c,
            linewidth=1.4,
            zorder=5,
        )
        ax.add_patch(muestra)
        ax.text(
            lx + 0.22,
            5.83,
            texto_l,
            fontsize=7.5,
            color="#37474F",
            fontweight="bold" if borde_c != "#B0BEC5" else "normal",
            va="center",
            ha="left",
            zorder=5,
        )
        lx -= 0.14

    # Color base inactivo solicitado: #B0BEC5
    COLOR_GRIS = "#B0BEC5"
    COLOR_GRIS_TXT = "#90A4AE"
    COLOR_ACTIVO_FLECHA = "#D32F2F"  # Rojo intenso para la transición activa del paso
    COLOR_RESUMEN_ACTIVO = "#0D47A1"  # Azul oscuro para cobertura en página final

    # Agrupar transiciones por par (origen, destino) respetando el orden formal
    grupos_aristas: Dict[Tuple[str, str], List[Transicion]] = {}
    for t in definicion.lista_transiciones:
        par = (t.origen, t.destino)
        grupos_aristas.setdefault(par, []).append(t)

    # Flecha entrante START --> q0
    pos_q0 = COORDENADAS_ESTADOS["q0"]
    start_activo = (
        (modo_resumen and estados_usados and "q0" in estados_usados)
        or (not modo_resumen and estado_actual == "q0")
    )
    color_start = (
        COLOR_RESUMEN_ACTIVO
        if modo_resumen and start_activo
        else ("#0D47A1" if start_activo else COLOR_GRIS)
    )
    _dibujar_flecha_recta(
        ax,
        (1.15, pos_q0[1]),
        pos_q0,
        color=color_start,
        grosor=2.2 if start_activo else 1.4,
        radio_origen=0.0,
        radio_destino=RADIO_ESTADO,
        zorder=3,
    )
    ax.text(
        1.08,
        pos_q0[1],
        "START",
        fontsize=8.5,
        fontweight="bold",
        color=color_start,
        va="center",
        ha="right",
        zorder=5,
    )

    # Dibujar las aristas y bucles con sus etiquetas
    for (origen, destino), lista_t in grupos_aristas.items():
        if origen not in COORDENADAS_ESTADOS or destino not in COORDENADAS_ESTADOS:
            continue

        # Determinar si alguna transición de este grupo está activa o fue usada
        arista_activa_paso = (
            not modo_resumen
            and transicion_activa is not None
            and any(t == transicion_activa for t in lista_t)
        )
        arista_usada_resumen = (
            modo_resumen
            and transiciones_usadas is not None
            and any((t.origen, t.lee) in transiciones_usadas for t in lista_t)
        )

        if arista_activa_paso:
            color_arista = COLOR_ACTIVO_FLECHA
            grosor_arista = 2.6
            z_arista = 4
        elif arista_usada_resumen:
            color_arista = COLOR_RESUMEN_ACTIVO
            grosor_arista = 2.3
            z_arista = 4
        else:
            color_arista = COLOR_GRIS
            grosor_arista = 1.3
            z_arista = 2

        p_orig = COORDENADAS_ESTADOS[origen]
        p_dest = COORDENADAS_ESTADOS[destino]

        # Caso 1: Bucle sobre el mismo estado (q0, q1, q2 arriba; q4 abajo)
        if origen == destino:
            orientacion = "abajo" if origen == "q4" else "arriba"
            _dibujar_arco_bucle(
                ax,
                p_orig,
                orientacion=orientacion,
                color=color_arista,
                grosor=grosor_arista,
                zorder=z_arista,
            )

            # Posicionar etiquetas del bucle sin solapamientos
            if orientacion == "arriba":
                y_base = p_orig[1] + 0.68
                dy = 0.21
                # Invertimos para que el primer elemento quede arriba del todo
                for idx, t in enumerate(reversed(lista_t)):
                    y_lbl = y_base + idx * dy
                    _dibujar_etiqueta_transicion(
                        ax,
                        (p_orig[0], y_lbl),
                        t,
                        transicion_activa=transicion_activa,
                        transiciones_usadas=transiciones_usadas,
                        modo_resumen=modo_resumen,
                    )
            else:
                # Bucle inferior de q4
                y_base = p_orig[1] - 0.67
                for idx, t in enumerate(lista_t):
                    y_lbl = y_base - idx * 0.20
                    _dibujar_etiqueta_transicion(
                        ax,
                        (p_orig[0], y_lbl),
                        t,
                        transicion_activa=transicion_activa,
                        transiciones_usadas=transiciones_usadas,
                        modo_resumen=modo_resumen,
                    )

        # Caso 2: Flecha entre estados distintos
        else:
            _dibujar_flecha_recta(
                ax,
                p_orig,
                p_dest,
                color=color_arista,
                grosor=grosor_arista,
                zorder=z_arista,
            )

            mx = (p_orig[0] + p_dest[0]) / 2.0
            my = (p_orig[1] + p_dest[1]) / 2.0

            # Ajustar posición de la etiqueta según la orientación de la flecha
            if abs(p_orig[1] - p_dest[1]) < 0.05:
                # Flecha horizontal (q0->q1, q1->q2, q2->qf, q3->q4)
                pos_lbl = (mx, my + 0.21)
                ha_align = "center"
            elif p_orig[0] < 5.5:
                # Flecha vertical izquierda (q1 -> q3)
                pos_lbl = (mx - 0.16, my)
                ha_align = "right"
            else:
                # Flecha vertical derecha (q4 -> q2)
                pos_lbl = (mx + 0.16, my)
                ha_align = "left"

            for idx, t in enumerate(lista_t):
                _dibujar_etiqueta_transicion(
                    ax,
                    (pos_lbl[0], pos_lbl[1] + idx * 0.20),
                    t,
                    transicion_activa=transicion_activa,
                    transiciones_usadas=transiciones_usadas,
                    modo_resumen=modo_resumen,
                    ha=ha_align,
                )

    # Dibujar los 6 estados (nodos)
    for estado, (cx, cy) in COORDENADAS_ESTADOS.items():
        es_actual = (not modo_resumen) and (estado == estado_actual)
        es_siguiente = (not modo_resumen) and (estado == estado_siguiente)
        es_usado = modo_resumen and estados_usados is not None and (estado in estados_usados)
        es_halt = (estado == definicion.estado_aceptacion)

        if modo_resumen:
            if es_usado:
                color_relleno = "#BBDEFB" if not es_halt else "#C8E6C9"
                color_borde = "#0D47A1" if not es_halt else "#1B5E20"
                color_texto = "#0D47A1" if not es_halt else "#1B5E20"
                grosor_borde = 2.5
            else:
                color_relleno = "#F5F7F8"
                color_borde = COLOR_GRIS
                color_texto = COLOR_GRIS_TXT
                grosor_borde = 1.4
        else:
            if es_actual and es_siguiente:
                # Bucle activo: estado actual (azul grueso) + anillo interno verde indicando que permanece ahí
                color_relleno = "#BBDEFB"
                color_borde = "#0D47A1"
                color_texto = "#0D47A1"
                grosor_borde = 3.0
            elif es_actual:
                color_relleno = "#BBDEFB"
                color_borde = "#0D47A1"
                color_texto = "#0D47A1"
                grosor_borde = 3.0
            elif es_siguiente:
                color_relleno = "#C8E6C9" if es_halt else "#DCEDC8"
                color_borde = "#2E7D32"
                color_texto = "#1B5E20"
                grosor_borde = 2.6
            else:
                color_relleno = "#F5F7F8"
                color_borde = COLOR_GRIS
                color_texto = COLOR_GRIS_TXT
                grosor_borde = 1.4

        circulo_ext = Circle(
            (cx, cy),
            radius=RADIO_ESTADO,
            facecolor=color_relleno,
            edgecolor=color_borde,
            linewidth=grosor_borde,
            zorder=6,
        )
        ax.add_patch(circulo_ext)

        # Si el estado actual y siguiente son el mismo en este paso, dibujar un anillo interno verde
        if not modo_resumen and es_actual and es_siguiente:
            anillo_destino = Circle(
                (cx, cy),
                radius=RADIO_ESTADO - 0.055,
                facecolor="none",
                edgecolor="#2E7D32",
                linewidth=1.6,
                linestyle="--",
                zorder=7,
            )
            ax.add_patch(anillo_destino)

        # Doble círculo para el estado de aceptación / paro qf (HALT)
        if es_halt:
            circulo_int = Circle(
                (cx, cy),
                radius=RADIO_ESTADO - 0.065,
                facecolor="none",
                edgecolor=color_borde,
                linewidth=grosor_borde * 0.85,
                zorder=7,
            )
            ax.add_patch(circulo_int)
            # Etiqueta HALT debajo de qf
            ax.text(
                cx,
                cy - RADIO_ESTADO - 0.17,
                "HALT",
                fontsize=8.5,
                fontweight="bold",
                color=color_borde,
                va="center",
                ha="center",
                zorder=8,
            )

        # Nombre del estado dentro del círculo (q0, q1, q2, q3, q4, qf)
        ax.text(
            cx,
            cy,
            estado,
            fontsize=11.5,
            fontweight="bold",
            color=color_texto,
            va="center",
            ha="center",
            zorder=8,
        )


def _dibujar_etiqueta_transicion(
    ax: plt.Axes,
    posicion: Tuple[float, float],
    transicion: Transicion,
    transicion_activa: Optional[Transicion],
    transiciones_usadas: Optional[Dict[Tuple[str, str], int]],
    modo_resumen: bool,
    ha: str = "center",
) -> None:
    """
    Dibuja la etiqueta de una transición individual ('lee / escribe, Mov').
    Si es la transición activa del paso (o fue usada en el resumen), la resalta
    con tipografía en negrita y una pastilla de fondo suave.
    """
    x, y = posicion
    es_activa = (not modo_resumen) and (transicion == transicion_activa)
    veces_usada = (
        transiciones_usadas.get((transicion.origen, transicion.lee), 0)
        if (modo_resumen and transiciones_usadas)
        else 0
    )

    texto = transicion.etiqueta
    if modo_resumen and veces_usada > 0:
        texto = f"{transicion.etiqueta}  (×{veces_usada})"

    if es_activa:
        ax.text(
            x,
            y,
            texto,
            fontsize=8.8,
            fontweight="bold",
            color="#B71C1C",
            va="center",
            ha=ha,
            zorder=9,
            bbox=dict(
                boxstyle="round,pad=0.18,rounding_size=0.15",
                facecolor="#FFEBEE",
                edgecolor="#D32F2F",
                linewidth=1.3,
            ),
        )
    elif modo_resumen and veces_usada > 0:
        ax.text(
            x,
            y,
            texto,
            fontsize=8.2,
            fontweight="bold",
            color="#0D47A1",
            va="center",
            ha=ha,
            zorder=9,
            bbox=dict(
                boxstyle="round,pad=0.14,rounding_size=0.12",
                facecolor="#E3F2FD",
                edgecolor="#1976D2",
                linewidth=1.0,
            ),
        )
    else:
        ax.text(
            x,
            y,
            texto,
            fontsize=8.0,
            fontweight="normal",
            color="#90A4AE",
            va="center",
            ha=ha,
            zorder=5,
        )


def _dibujar_bloque_cinta_individual(
    ax: plt.Axes,
    cinta: List[str],
    pos_cabezal: int,
    estado_cabezal: str,
    x_centro: float,
    y_celda: float,
    titulo_cinta: str,
    celdas_modificadas: Set[int],
    color_flecha_cabezal: str = "#D32F2F",
    etiqueta_cabezal_extra: str = "",
) -> None:
    """
    Dibuja un arreglo horizontal de celdas cuadradas con bordes, índices superiores,
    resaltado naranja/amarillo en celdas sobrescritas y una flecha inferior apuntando
    a la posición del cabezal junto al nombre del estado.
    """
    num_celdas = len(cinta)
    lado = min(0.45, 4.35 / max(num_celdas, 1))
    ancho_total = num_celdas * lado
    x_inicio = x_centro - ancho_total / 2.0

    # Título encima de la cinta
    ax.text(
        x_centro,
        y_celda + lado + 0.30,
        titulo_cinta,
        fontsize=8.8,
        fontweight="bold",
        color="#263238",
        va="center",
        ha="center",
        zorder=6,
    )

    for idx, simbolo in enumerate(cinta):
        cx = x_inicio + idx * lado
        fue_modificada = idx in celdas_modificadas
        es_cabezal = idx == pos_cabezal

        if fue_modificada:
            # Celda recién sobrescrita destacada en naranja/amarillo fuerte
            color_fondo = "#FFE082"
            color_borde = "#E65100"
            grosor = 2.3
            color_simbolo = "#BF360C"
        elif es_cabezal:
            color_fondo = "#E3F2FD"
            color_borde = "#0D47A1"
            grosor = 2.0
            color_simbolo = "#0D47A1"
        elif simbolo == "Δ":
            color_fondo = "#FAFAFA"
            color_borde = "#B0BEC5"
            grosor = 1.1
            color_simbolo = "#78909C"
        else:
            color_fondo = "#FFFFFF"
            color_borde = "#455A64"
            grosor = 1.3
            color_simbolo = "#263238"

        rect = Rectangle(
            (cx, y_celda),
            lado,
            lado,
            facecolor=color_fondo,
            edgecolor=color_borde,
            linewidth=grosor,
            zorder=6 if (fue_modificada or es_cabezal) else 4,
        )
        ax.add_patch(rect)

        # Índice de celda arriba
        ax.text(
            cx + lado / 2.0,
            y_celda + lado + 0.09,
            str(idx),
            fontsize=6.8,
            color="#78909C",
            va="center",
            ha="center",
            zorder=6,
        )

        # Símbolo dentro de la celda
        ax.text(
            cx + lado / 2.0,
            y_celda + lado / 2.0,
            simbolo,
            fontsize=11.5,
            fontweight="bold",
            color=color_simbolo,
            va="center",
            ha="center",
            zorder=7,
        )

        # Indicador superior si esta celda acaba de ser sobrescrita
        if fue_modificada:
            ax.text(
                cx + lado / 2.0,
                y_celda + lado + 0.19,
                "★",
                fontsize=8.5,
                fontweight="bold",
                color="#E65100",
                va="center",
                ha="center",
                zorder=8,
            )

        # Flecha debajo apuntando a la posición del cabezal junto al estado
        if es_cabezal:
            px = cx + lado / 2.0
            # Triángulo / flecha apuntando hacia arriba a la base de la celda
            punta_y = y_celda - 0.03
            base_y = y_celda - 0.20
            triangulo = Polygon(
                [[px, punta_y], [px - 0.09, base_y], [px + 0.09, base_y]],
                closed=True,
                facecolor=color_flecha_cabezal,
                edgecolor=color_flecha_cabezal,
                zorder=8,
            )
            ax.add_patch(triangulo)

            etiqueta_est = f"Cabezal: {estado_cabezal}"
            if etiqueta_cabezal_extra:
                etiqueta_est += f" ({etiqueta_cabezal_extra})"

            ax.text(
                px,
                base_y - 0.13,
                etiqueta_est,
                fontsize=8.2,
                fontweight="bold",
                color=color_flecha_cabezal,
                va="center",
                ha="center",
                zorder=9,
                bbox=dict(
                    boxstyle="round,pad=0.14,rounding_size=0.12",
                    facecolor="#FFF8F8" if color_flecha_cabezal == "#D32F2F" else "#F0F7FF",
                    edgecolor=color_flecha_cabezal,
                    linewidth=1.0,
                ),
            )


def _dibujar_encabezado_paso(
    ax: plt.Axes,
    resultado: ResultadoSimulacion,
    paso: PasoSimulacion,
) -> None:
    """
    Dibuja el bloque superior informativo de cada página de simulación paso a paso.
    """
    # Barra de título superior azul marino
    barra_titulo = FancyBboxPatch(
        (0.35, 6.88),
        10.30,
        0.40,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        facecolor="#0D47A1",
        edgecolor="#0D47A1",
        zorder=2,
    )
    ax.add_patch(barra_titulo)

    titulo_izq = (
        f"{resultado.nombre_caso}:  {resultado.cadena_entrada}  →  {resultado.cadena_salida}"
        f"   |   Paso {paso.numero_paso} de {resultado.total_pasos}"
    )
    ax.text(
        0.55,
        7.08,
        titulo_izq,
        fontsize=11.5,
        fontweight="bold",
        color="#FFFFFF",
        va="center",
        ha="left",
        zorder=5,
    )

    es_halt = paso.estado_siguiente == resultado.definicion.estado_aceptacion
    subtitulo_der = (
        "¡ESTADO DE ACEPTACIÓN (HALT) ALCANZADO!"
        if es_halt
        else "Simulación Paso a Paso — Incremento Binario (n + 1)"
    )
    ax.text(
        10.45,
        7.08,
        subtitulo_der,
        fontsize=9.5,
        fontweight="bold",
        color="#FFE082" if es_halt else "#E3F2FD",
        va="center",
        ha="right",
        zorder=5,
    )

    # Tres tarjetas informativas debajo de la barra de título
    # Tarjeta 1: Estado actual -> Estado siguiente
    card1 = FancyBboxPatch(
        (0.35, 6.14),
        3.20,
        0.64,
        boxstyle="round,pad=0.03,rounding_size=0.07",
        facecolor="#F8FAFC",
        edgecolor="#B0BEC5",
        linewidth=1.1,
        zorder=2,
    )
    ax.add_patch(card1)
    ax.text(
        1.95,
        6.62,
        "ESTADO ACTUAL  →  ESTADO SIGUIENTE",
        fontsize=7.5,
        fontweight="bold",
        color="#546E7A",
        va="center",
        ha="center",
        zorder=5,
    )
    est_sig_txt = f"{paso.estado_siguiente} (HALT)" if es_halt else paso.estado_siguiente
    ax.text(
        1.95,
        6.34,
        f"{paso.estado_actual}   →   {est_sig_txt}",
        fontsize=11.0,
        fontweight="bold",
        color="#0D47A1",
        va="center",
        ha="center",
        zorder=5,
    )

    # Tarjeta 2: Transición aplicada
    card2 = FancyBboxPatch(
        (3.70, 6.14),
        3.35,
        0.64,
        boxstyle="round,pad=0.03,rounding_size=0.07",
        facecolor="#F8FAFC",
        edgecolor="#B0BEC5",
        linewidth=1.1,
        zorder=2,
    )
    ax.add_patch(card2)
    ax.text(
        5.375,
        6.62,
        "TRANSICIÓN APLICADA  δ(q, a)",
        fontsize=7.5,
        fontweight="bold",
        color="#546E7A",
        va="center",
        ha="center",
        zorder=5,
    )
    ax.text(
        5.375,
        6.34,
        f"{paso.transicion.etiqueta}    [ δ({paso.estado_actual}, {paso.simbolo_leido}) = ({paso.estado_siguiente}, {paso.simbolo_escrito}, {paso.movimiento}) ]",
        fontsize=9.5,
        fontweight="bold",
        color="#263238",
        va="center",
        ha="center",
        zorder=5,
    )

    # Tarjeta 3: ¿Sobrescribe la cinta? (resaltado en verde / rojo)
    if paso.sobrescribe:
        fondo_sob = "#E8F5E9"
        borde_sob = "#2E7D32"
        texto_sob = "#1B5E20"
    else:
        fondo_sob = "#FFEBEE"
        borde_sob = "#C62828"
        texto_sob = "#B71C1C"

    card3 = FancyBboxPatch(
        (7.20, 6.14),
        3.45,
        0.64,
        boxstyle="round,pad=0.03,rounding_size=0.07",
        facecolor=fondo_sob,
        edgecolor=borde_sob,
        linewidth=1.6,
        zorder=2,
    )
    ax.add_patch(card3)
    ax.text(
        8.925,
        6.62,
        "¿SOBRESCRIBE LA CINTA?",
        fontsize=7.5,
        fontweight="bold",
        color=texto_sob,
        va="center",
        ha="center",
        zorder=5,
    )
    ax.text(
        8.925,
        6.34,
        paso.texto_sobrescritura_pdf,
        fontsize=10.2,
        fontweight="bold",
        color=texto_sob,
        va="center",
        ha="center",
        zorder=5,
    )


def generar_pdf_simulacion(resultado: ResultadoSimulacion, ruta_pdf: str) -> None:
    """
    Genera el archivo PDF horizontal (11 x 7.5 pulgadas) para un caso de prueba:
      - 1 página por cada paso (desde Paso 0 hasta HALT en qf)
      - 1 página final de resumen con el recorrido acumulado (cobertura del grafo),
        Cinta Inicial, Cinta Final (HALT), total de pasos y total de sobrescrituras.
    """
    directorio_salida = os.path.dirname(ruta_pdf)
    if directorio_salida:
        os.makedirs(directorio_salida, exist_ok=True)

    with PdfPages(ruta_pdf) as pdf:
        # ---------------------------------------------------------------------
        # A. PÁGINAS DE SIMULACIÓN PASO A PASO (DESDE PASO 0 HASTA HALT)
        # ---------------------------------------------------------------------
        for paso in resultado.pasos:
            fig = plt.figure(figsize=(11.0, 7.5), facecolor="#F4F6F8")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 11.0)
            ax.set_ylim(0, 7.5)
            ax.set_aspect("equal")
            ax.axis("off")

            # 1. Bloque superior: Encabezado informativo
            _dibujar_encabezado_paso(ax, resultado, paso)

            # 2. Bloque central: Diagrama del autómata en cuadrícula
            dibujar_diagrama_automata(
                ax,
                definicion=resultado.definicion,
                estado_actual=paso.estado_actual,
                estado_siguiente=paso.estado_siguiente,
                transicion_activa=paso.transicion,
                modo_resumen=False,
            )

            # 3. Bloque inferior: Diagrama de la cinta (Antes y Después del paso)
            panel_cinta = FancyBboxPatch(
                (0.35, 0.22),
                10.30,
                1.88,
                boxstyle="round,pad=0.06,rounding_size=0.10",
                facecolor="#FFFFFF",
                edgecolor="#CFD8DC",
                linewidth=1.2,
                zorder=1,
            )
            ax.add_patch(panel_cinta)

            ax.text(
                0.55,
                1.93,
                "ESTADO DE LA CINTA Y MOVIMIENTO DEL CABEZAL EN ESTE PASO",
                fontsize=8.5,
                fontweight="bold",
                color="#37474F",
                va="center",
                ha="left",
                zorder=5,
            )

            if paso.sobrescribe:
                nota_celda = (
                    f"★ Celda {paso.cabezal_antes} sobrescrita: "
                    f"'{paso.simbolo_leido}' → '{paso.simbolo_escrito}' (resaltada en naranja/amarillo)"
                )
                color_nota = "#E65100"
            else:
                nota_celda = (
                    f"Celda {paso.cabezal_antes} sin cambios: se mantiene '{paso.simbolo_leido}'"
                )
                color_nota = "#546E7A"

            ax.text(
                10.45,
                1.93,
                nota_celda,
                fontsize=8.0,
                fontweight="bold",
                color=color_nota,
                va="center",
                ha="right",
                zorder=5,
            )

            # Cinta ANTES (izquierda)
            _dibujar_bloque_cinta_individual(
                ax,
                cinta=paso.cinta_antes,
                pos_cabezal=paso.cabezal_antes,
                estado_cabezal=paso.estado_actual,
                x_centro=2.85,
                y_celda=0.88,
                titulo_cinta=f"1. Cinta ANTES del Paso {paso.numero_paso}",
                celdas_modificadas=set(),
                color_flecha_cabezal="#0D47A1",
                etiqueta_cabezal_extra=f"lee '{paso.simbolo_leido}'",
            )

            # Flecha central de transformación entre Cinta Antes y Cinta Después
            ax.text(
                5.50,
                1.22,
                f"{paso.transicion.etiqueta}",
                fontsize=8.5,
                fontweight="bold",
                color="#D32F2F",
                va="center",
                ha="center",
                zorder=7,
            )
            flecha_cintas = FancyArrowPatch(
                posA=(5.18, 1.06),
                posB=(5.82, 1.06),
                arrowstyle="-|>",
                mutation_scale=14,
                lw=2.2,
                color="#D32F2F",
                zorder=7,
            )
            ax.add_patch(flecha_cintas)

            # Cinta DESPUÉS (derecha) con flecha roja bajo el cabezal y celda sobrescrita en naranja
            celdas_mod = {paso.cabezal_antes} if paso.sobrescribe else set()
            est_despues_lbl = (
                f"{paso.estado_siguiente} - HALT"
                if paso.estado_siguiente == resultado.definicion.estado_aceptacion
                else paso.estado_siguiente
            )
            _dibujar_bloque_cinta_individual(
                ax,
                cinta=paso.cinta_despues,
                pos_cabezal=paso.cabezal_despues,
                estado_cabezal=est_despues_lbl,
                x_centro=8.15,
                y_celda=0.88,
                titulo_cinta=f"2. Cinta DESPUÉS del Paso {paso.numero_paso} (Mov: {paso.movimiento})",
                celdas_modificadas=celdas_mod,
                color_flecha_cabezal="#D32F2F",
                etiqueta_cabezal_extra=f"pos. {paso.cabezal_despues}",
            )

            pdf.savefig(fig)
            plt.close(fig)

        # ---------------------------------------------------------------------
        # B. PÁGINA FINAL DE RESUMEN Y COBERTURA DEL CASO
        # ---------------------------------------------------------------------
        fig = plt.figure(figsize=(11.0, 7.5), facecolor="#F4F6F8")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 11.0)
        ax.set_ylim(0, 7.5)
        ax.set_aspect("equal")
        ax.axis("off")

        # Calcular cobertura acumulada de estados y transiciones en este caso
        estados_usados: Set[str] = {resultado.definicion.estado_inicial}
        transiciones_usadas: Dict[Tuple[str, str], int] = {}
        for p in resultado.pasos:
            estados_usados.add(p.estado_actual)
            estados_usados.add(p.estado_siguiente)
            clave = (p.transicion.origen, p.transicion.lee)
            transiciones_usadas[clave] = transiciones_usadas.get(clave, 0) + 1

        # Encabezado de la página final de resumen
        barra_resumen = FancyBboxPatch(
            (0.35, 6.88),
            10.30,
            0.40,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            facecolor="#1B5E20",
            edgecolor="#1B5E20",
            zorder=2,
        )
        ax.add_patch(barra_resumen)

        ax.text(
            0.55,
            7.08,
            f"RESUMEN FINAL Y RECORRIDO ACUMULADO — {resultado.nombre_caso.upper()}",
            fontsize=11.5,
            fontweight="bold",
            color="#FFFFFF",
            va="center",
            ha="left",
            zorder=5,
        )
        ax.text(
            10.45,
            7.08,
            f"Resultado: ACEPTADO / HALT en '{resultado.estado_final}' (Cabezal validado en '$')",
            fontsize=9.5,
            fontweight="bold",
            color="#C8E6C9",
            va="center",
            ha="right",
            zorder=5,
        )

        # 4 tarjetas de métricas finales
        bin_in = resultado.cadena_entrada.lstrip("$")
        bin_out = resultado.cadena_salida.lstrip("$")
        sub_dec = (
            f"({int(bin_in, 2)} + 1 = {int(bin_out, 2)})"
            if (bin_in.isdigit() and bin_out.isdigit())
            else ""
        )

        tarjetas_resumen = [
            (
                0.35,
                2.50,
                "ENTRADA → SALIDA",
                f"{resultado.cadena_entrada} → {resultado.cadena_salida} {sub_dec}",
                "#0D47A1",
                "#F8FAFC",
            ),
            (
                2.95,
                2.40,
                "TOTAL DE PASOS",
                f"{resultado.total_pasos} pasos (0 al {resultado.total_pasos})",
                "#0D47A1",
                "#F8FAFC",
            ),
            (
                5.45,
                2.50,
                "VECES QUE SOBRESCRIBIÓ",
                f"{resultado.total_sobrescrituras} sobrescrituras",
                "#E65100",
                "#FFF8E1",
            ),
            (
                8.05,
                2.60,
                "COBERTURA DEL AUTÓMATA",
                f"{len(estados_usados)}/6 estados | {len(transiciones_usadas)}/13 trans.",
                "#1B5E20",
                "#E8F5E9",
            ),
        ]

        for x_c, w_c, tit_c, val_c, col_c, bg_c in tarjetas_resumen:
            caja = FancyBboxPatch(
                (x_c, 6.14),
                w_c,
                0.64,
                boxstyle="round,pad=0.03,rounding_size=0.07",
                facecolor=bg_c,
                edgecolor=col_c if bg_c != "#F8FAFC" else "#B0BEC5",
                linewidth=1.3,
                zorder=2,
            )
            ax.add_patch(caja)
            ax.text(
                x_c + w_c / 2.0,
                6.62,
                tit_c,
                fontsize=7.3,
                fontweight="bold",
                color="#546E7A",
                va="center",
                ha="center",
                zorder=5,
            )
            ax.text(
                x_c + w_c / 2.0,
                6.34,
                val_c,
                fontsize=9.5,
                fontweight="bold",
                color=col_c,
                va="center",
                ha="center",
                zorder=5,
            )

        # Diagrama de cobertura en el centro (resalta en azul oscuro estados/flechas usados)
        dibujar_diagrama_automata(
            ax,
            definicion=resultado.definicion,
            estados_usados=estados_usados,
            transiciones_usadas=transiciones_usadas,
            modo_resumen=True,
        )

        # Bloque inferior: Comparación de Cinta Inicial vs Cinta Final (HALT)
        panel_cinta_res = FancyBboxPatch(
            (0.35, 0.22),
            10.30,
            1.88,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor="#FFFFFF",
            edgecolor="#CFD8DC",
            linewidth=1.2,
            zorder=1,
        )
        ax.add_patch(panel_cinta_res)

        ax.text(
            0.55,
            1.93,
            "COMPARACIÓN DE CINTA INICIAL (START) VS. CINTA FINAL (HALT)",
            fontsize=8.5,
            fontweight="bold",
            color="#37474F",
            va="center",
            ha="left",
            zorder=5,
        )
        ax.text(
            10.45,
            1.93,
            "★ Celdas que cambiaron respecto a la cinta inicial resaltadas en naranja/amarillo",
            fontsize=8.0,
            fontweight="bold",
            color="#E65100",
            va="center",
            ha="right",
            zorder=5,
        )

        _dibujar_bloque_cinta_individual(
            ax,
            cinta=resultado.cinta_inicial,
            pos_cabezal=0,
            estado_cabezal=f"{resultado.definicion.estado_inicial} (START)",
            x_centro=2.85,
            y_celda=0.88,
            titulo_cinta=f"Cinta Inicial: {resultado.cadena_entrada}",
            celdas_modificadas=set(),
            color_flecha_cabezal="#0D47A1",
            etiqueta_cabezal_extra="inicio",
        )

        ax.text(
            5.50,
            1.24,
            f"n + 1\n({resultado.total_pasos} pasos)",
            fontsize=8.2,
            fontweight="bold",
            color="#1B5E20",
            va="center",
            ha="center",
            zorder=7,
        )
        flecha_res = FancyArrowPatch(
            posA=(5.15, 0.98),
            posB=(5.85, 0.98),
            arrowstyle="-|>",
            mutation_scale=15,
            lw=2.4,
            color="#1B5E20",
            zorder=7,
        )
        ax.add_patch(flecha_res)

        # Identificar todas las celdas cuyo valor final difiere del inicial
        celdas_cambiadas_final = {
            idx
            for idx, (s_ini, s_fin) in enumerate(
                zip(resultado.cinta_inicial, resultado.cinta_final)
            )
            if s_ini != s_fin
        }

        _dibujar_bloque_cinta_individual(
            ax,
            cinta=resultado.cinta_final,
            pos_cabezal=resultado.cabezal_final,
            estado_cabezal=f"{resultado.estado_final} (HALT)",
            x_centro=8.15,
            y_celda=0.88,
            titulo_cinta=f"Cinta Final (HALT): {resultado.cadena_salida}",
            celdas_modificadas=celdas_cambiadas_final,
            color_flecha_cabezal="#D32F2F",
            etiqueta_cabezal_extra="en '$'",
        )

        pdf.savefig(fig)
        plt.close(fig)


# =============================================================================
# 5. GESTIÓN DE CASOS PREDEFINIDOS, MENÚ INTERACTIVO Y CLI
# =============================================================================

CASOS_OFICIALES = {
    "A": {
        "nombre": "Caso A",
        "archivo": os.path.join("casos", "caso_a.txt"),
        "pdf": os.path.join("salida", "Simulacion_Caso_A.pdf"),
    },
    "B": {
        "nombre": "Caso B",
        "archivo": os.path.join("casos", "caso_b.txt"),
        "pdf": os.path.join("salida", "Simulacion_Caso_B.pdf"),
    },
    "C": {
        "nombre": "Caso C",
        "archivo": os.path.join("casos", "caso_c.txt"),
        "pdf": os.path.join("salida", "Simulacion_Caso_C.pdf"),
    },
}


def ejecutar_caso(
    ruta_txt: str,
    ruta_pdf: str,
    nombre_caso: str = "Caso Personalizado",
    cadena_override: Optional[str] = None,
) -> ResultadoSimulacion:
    """
    Lee el archivo .txt, ejecuta la simulación de la Máquina de Turing,
    imprime la tabla completa en consola y genera el archivo PDF visual.
    """
    definicion = leer_archivo_mt(ruta_txt)
    resultado = simular_maquina_turing(
        definicion=definicion,
        cadena_entrada=cadena_override,
        nombre_caso=nombre_caso,
    )
    imprimir_tabla_consola(resultado)
    print(f"  [*] Generando reporte visual PDF en: '{ruta_pdf}' ...")
    generar_pdf_simulacion(resultado, ruta_pdf)
    tam_kb = os.path.getsize(ruta_pdf) / 1024.0
    total_paginas = len(resultado.pasos) + 1
    print(
        f"  [✓] PDF generado exitosamente: '{ruta_pdf}' "
        f"({total_paginas} páginas, {tam_kb:.1f} KB)\n"
    )
    return resultado


def ejecutar_caso_oficial(clave: str) -> ResultadoSimulacion:
    """Ejecuta uno de los casos oficiales ('A', 'B' o 'C')."""
    info = CASOS_OFICIALES[clave.upper()]
    return ejecutar_caso(
        ruta_txt=info["archivo"],
        ruta_pdf=info["pdf"],
        nombre_caso=info["nombre"],
    )


def mostrar_menu_interactivo() -> None:
    """Muestra el menú interactivo en consola para seleccionar los casos."""
    while True:
        print("\n" + "=" * 72)
        print("  SIMULADOR Y GRAFICADOR DE MÁQUINA DE TURING (INCREMENTO BINARIO n + 1)")
        print("=" * 72)
        print("  [1] Ejecutar Caso A  (casos/caso_a.txt -> salida/Simulacion_Caso_A.pdf)")
        print("  [2] Ejecutar Caso B  (casos/caso_b.txt -> salida/Simulacion_Caso_B.pdf)")
        print("  [3] Ejecutar Caso C  (casos/caso_c.txt -> salida/Simulacion_Caso_C.pdf)")
        print("  [4] Ejecutar TODOS los casos (A, B y C de una sola vez)")
        print("  [5] Cargar cualquier otro archivo .txt personalizado")
        print("  [0] Salir")
        print("-" * 72)

        try:
            opcion = input("  Selecciona una opción [0-5]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Saliendo del simulador...")
            break

        if opcion == "1":
            ejecutar_caso_oficial("A")
        elif opcion == "2":
            ejecutar_caso_oficial("B")
        elif opcion == "3":
            ejecutar_caso_oficial("C")
        elif opcion == "4":
            for clave in ("A", "B", "C"):
                ejecutar_caso_oficial(clave)
        elif opcion == "5":
            ruta_custom = input("  Ingresa la ruta del archivo .txt: ").strip()
            if not ruta_custom:
                print("  [!] Ruta vacía. Intenta de nuevo.")
                continue
            nombre_base = os.path.splitext(os.path.basename(ruta_custom))[0]
            ruta_pdf_custom = os.path.join("salida", f"Simulacion_{nombre_base}.pdf")
            try:
                ejecutar_caso(
                    ruta_txt=ruta_custom,
                    ruta_pdf=ruta_pdf_custom,
                    nombre_caso=f"Caso ({nombre_base})",
                )
            except Exception as err:
                print(f"  [ERROR] No se pudo ejecutar el archivo: {err}")
        elif opcion == "0":
            print("  ¡Hasta luego!")
            break
        else:
            print("  [!] Opción no válida. Por favor elige un número entre 0 y 5.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulador y Graficador de Máquina de Turing (Incremento Binario n + 1)"
    )
    parser.add_argument(
        "--caso",
        choices=["a", "b", "c", "A", "B", "C"],
        help="Ejecuta un caso de prueba oficial (A, B o C).",
    )
    parser.add_argument(
        "--todos",
        action="store_true",
        help="Ejecuta automáticamente los 3 casos de prueba (A, B y C) y genera sus PDFs.",
    )
    parser.add_argument(
        "--archivo",
        type=str,
        help="Ruta a un archivo .txt personalizado con la definición de la Máquina de Turing.",
    )
    parser.add_argument(
        "--cadena",
        type=str,
        default=None,
        help="Cadena binaria de entrada opcional para sobrescribir o completar el archivo .txt.",
    )
    parser.add_argument(
        "--pdf",
        type=str,
        default=None,
        help="Ruta de salida personalizada para el archivo PDF generado.",
    )

    args = parser.parse_args()

    if args.todos:
        for clave in ("A", "B", "C"):
            ejecutar_caso_oficial(clave)
    elif args.caso:
        ejecutar_caso_oficial(args.caso.upper())
    elif args.archivo:
        nombre_base = os.path.splitext(os.path.basename(args.archivo))[0]
        ruta_pdf = args.pdf or os.path.join("salida", f"Simulacion_{nombre_base}.pdf")
        ejecutar_caso(
            ruta_txt=args.archivo,
            ruta_pdf=ruta_pdf,
            nombre_caso=f"Caso ({nombre_base})",
            cadena_override=args.cadena,
        )
    else:
        mostrar_menu_interactivo()


if __name__ == "__main__":
    main()
