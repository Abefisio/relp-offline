"""Interface Streamlit para análise de imagens térmicas FLIR C2 — versão offline (sem login)."""

# ── Shim: Pyodide omite classes SSL de http.client e urllib.request.
# fpdf2 importa ambas no carregamento; injetamos stubs antes do import.
import http.client as _hc
for _n in ("HTTPSConnection", "HTTPConnection"):
    if not hasattr(_hc, _n):
        setattr(_hc, _n, type(_n, (object,), {}))
import urllib.request as _ur
for _n in ("HTTPSHandler", "HTTPHandler"):
    if not hasattr(_ur, _n):
        setattr(_ur, _n, type(_n, (object,), {}))

import io
import json
import os
import tempfile
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # backend sem display, para renderizar a imagem do PDF
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path

import flyr
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
# [OFFLINE] Autenticação removida — sem login na versão iPad/offline.
# import streamlit_authenticator as stauth
# from streamlit_authenticator.utilities.hasher import Hasher
# import yaml
from fpdf import FPDF
# [OFFLINE] Pyodide não inclui PIL._imagingcms (sem suporte a perfis ICC).
# fpdf2 chama is_iccp_valid() para qualquer imagem com chunk iCCP.
# Patch robusto: função nomeada (não lambda), aplicada no módulo E na
# referência de fpdf.fpdf caso exista cópia local lá.
import fpdf.image_parsing as _fip
def _no_icc(*a, **k): return False  # retorna False = "sem perfil ICC válido"
_fip.is_iccp_valid = _no_icc
try:
    import fpdf.fpdf as _ff
    if hasattr(_ff, "is_iccp_valid"):
        _ff.is_iccp_valid = _no_icc
except Exception:
    pass
from PIL import Image

EMISSIVITY = 0.98  # emissividade fixa da pele humana (literatura), sobrepõe o padrão do arquivo
_IS_CLOUD = False  # [OFFLINE] sempre local; sem variável de ambiente
# [OFFLINE] DejaVu copiado para assets/fonts/ — não depende do caminho do matplotlib.
_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")

# Paletas customizadas (colorscales plotly: [posição, cor hex]) para os mapas de imagem individual.
PROTOCOLS = {
    "Padrão Clínico": [[0, "#0033cc"], [0.25, "#00cccc"], [0.5, "#66cc00"], [0.75, "#ffcc00"], [1, "#cc0000"]],
    "Alto Contraste (Bordas)": [[0, "#000033"], [0.33, "#0066ff"], [0.5, "#ffffff"], [0.66, "#ff9900"], [1, "#990000"]],
    "Isotermas (Assimetria)": [[0, "#000033"], [0.14, "#0033cc"], [0.28, "#ffffff"], [0.42, "#0033cc"], [0.56, "#ffffff"], [0.7, "#cc3300"], [0.84, "#ffffff"], [1, "#cc3300"]],
    "Escala de Cinza (Impressão)": [[0, "#000000"], [1, "#ffffff"]],
    "Diagnóstico Articular": [[0, "#001a4d"], [0.3, "#0080ff"], [0.55, "#ffdd00"], [0.8, "#ff4400"], [1, "#ff0000"]],
    "Diagnóstico Muscular": [[0, "#1a0d00"], [0.3, "#663300"], [0.6, "#cc6600"], [0.85, "#ff9933"], [1, "#ffcc99"]],
    "Diagnóstico Nervoso": [[0, "#0d001a"], [0.35, "#4d0099"], [0.6, "#0099cc"], [0.8, "#00e6e6"], [1, "#e6ffff"]],
    "Alerta Térmico (ΔT)": [[0, "#009933"], [0.5, "#009933"], [0.65, "#ffcc00"], [0.8, "#ff6600"], [1, "#cc0000"]],
}


# ── Paletas profissionais (fonte de referência de termografia clínica) ────────────────────────
# JSON com 21 paletas derivadas de uma fonte de referência de termografia clínica; cada uma = 256
# amostras RGB do frio (0) ao quente (255). Ver assets/palettes/visionfy_palettes.json.
_PALETTES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "palettes",
                              "visionfy_palettes.json")

# >>> Paletas exibidas no seletor, na ordem do JSON. Todas as 21 estão habilitadas. Para ocultar
#     alguma, comente/remova a linha; para reordenar, mova a linha. Os nomes devem bater exatamente
#     com as chaves de assets/palettes/visionfy_palettes.json.
ENABLED_PALETTES = [
    "Visceral", "Articular",                                 # gerais
    "Mama 1", "Mama 2", "Mama 3", "Mama 4",                  # mama
    "Músculo 1", "Músculo 2",                                # músculo
    "Nervo 1", "Nervo 2", "Nervo 3", "Nervo 4", "Nervo 5",   # nervo
    "Pele",                                                  # pele
    "Termoguiado 1", "Termoguiado 2",                        # termoguiado
    "Tireoide/Peq partes",                                   # tireoide / pequenas partes
    "Vascular 1", "Vascular 2",                              # vascular
    "Venoso 1", "Venoso 2",                                  # venoso
]


@st.cache_data(show_spinner=False)
def load_palettes():
    """Carrega TODAS as paletas do JSON e converte cada uma em colorscale Plotly
    (lista [posição, 'rgb(r,g,b)'] a partir das 256 amostras frio→quente). Cacheada: lê o arquivo
    uma vez. Retorna {nome: (colorscale, span_default)}. span_default = (min, max) global do arquivo."""
    with open(_PALETTES_PATH, encoding="utf-8") as f:
        data = json.load(f)
    sd = data.get("span_default_C", {"min": 25, "max": 38})
    span_default = (float(sd["min"]), float(sd["max"]))
    out = {}
    for name, pal in data["palettes"].items():
        colors = pal["colors_cold_to_hot"]  # 256 x [R,G,B]
        n = len(colors)
        colorscale = [[i / (n - 1), f"rgb({r},{g},{b})"] for i, (r, g, b) in enumerate(colors)]
        out[name] = (colorscale, span_default)
    return out


# Parte 1 — rótulos de EXIBIÇÃO. Só a camada visual muda: as chaves internas (acima e no JSON)
# continuam sendo a referência de colormap/span/clamp/cálculos. Paleta ausente daqui exibe a chave.
DISPLAY_NAMES = {
    "Visceral": "Visc", "Articular": "Art",
    "Mama 1": "Torax1", "Mama 2": "Torax2", "Mama 3": "Torax3", "Mama 4": "Torax4",
    "Músculo 1": "Miofáscia1", "Músculo 2": "Miofáscia2",
    "Nervo 1": "Neurofibra1", "Nervo 2": "Neurofibra2", "Nervo 3": "Neurofibra3",
    "Nervo 4": "Neurofibra4", "Nervo 5": "Neurofibra5",
    "Pele": "Epitelio1",
    "Termoguiado 1": "Thermal1", "Termoguiado 2": "Thermal2",
    "Tireoide/Peq partes": "Small Area",
    "Vascular 1": "Vascular 1", "Vascular 2": "Vascular 2",
    "Venoso 1": "Venoso 1", "Venoso 2": "Venoso 2",
}
# rótulos de exibição não podem colidir (senão o dropdown fica ambíguo)
assert len(set(DISPLAY_NAMES.values())) == len(DISPLAY_NAMES), "DISPLAY_NAMES tem rótulos duplicados"


def palette_label(key):
    """Rótulo de exibição da paleta (Parte 1). Chave sem tradução exibe a própria chave."""
    return DISPLAY_NAMES.get(key, key)


# Parte 2 — visibilidade das paletas no dropdown. Persistida em JSON {chave_interna: bool}.
# "Ocultar" é só visibilidade: nunca apaga a paleta do JSON nem do carregamento; sempre reversível.
_VISIBILITY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "palettes",
                                "palette_visibility.json")


def load_visibility():
    """Lê o estado de visibilidade {chave: bool}. Arquivo ausente/corrompido → {} (tudo visível,
    pois chave ausente assume True em quem consulta)."""
    try:
        with open(_VISIBILITY_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_visibility(vis):
    """Grava o estado de visibilidade (persiste entre sessões)."""
    with open(_VISIBILITY_PATH, "w", encoding="utf-8") as f:
        json.dump(vis, f, ensure_ascii=False, indent=2)


def _section_label(text):
    """Rótulo de seção com o accent da marca RELP (barra lateral esquerda), para distinguir os blocos
    'Imagens de temperatura' e 'Mapa de Diferença (ΔT)'. Só exibição."""
    st.markdown(f"<div class='rta-seclabel'>{text}</div>", unsafe_allow_html=True)


def analysis_palette_controls(key_prefix):
    """Controles compartilhados dos Padrões de Análise (modos de comparação): seletor único de paleta
    (lê visible_keys da Configuração de Imagens) + par único Mín/Máx °C (default 25/38), aplicado às
    DUAS imagens de temperatura. Retorna (colorscale, span_min, span_max) ou (None, None, None) se
    nenhuma paleta estiver visível (exibe o aviso de estado-limite apontando para a Configuração de
    Imagens). Só exibição — não toca em nenhum cálculo."""
    visible_keys = [k for k in ENABLED_PALETTES if load_visibility().get(k, True)]
    if not visible_keys:
        st.warning("Nenhuma paleta ativa — mostre ao menos uma na **Configuração de Imagens** (barra lateral).")
        return None, None, None
    span_def = next(iter(load_palettes().values()))[1]  # (min, max) padrão global do JSON (25, 38)
    # Layout: dropdown compacto (~30% da largura) + Mín/Máx de larguras iguais, alinhados na mesma
    # linha; coluna final é só respiro (não ocupa a linha inteira). Container keyed → CSS escopado.
    with st.container(key=f"rtactl_pal_{key_prefix}"):
        pcol, mincol, maxcol, _sp = st.columns([3, 2, 2, 3])
        palette_name = pcol.selectbox("Padrão de Análise", visible_keys, format_func=palette_label,
                                      key=f"{key_prefix}_palette")
        span_min = mincol.number_input("Mín °C", value=float(span_def[0]), step=0.5, format="%.1f",
                                       key=f"{key_prefix}_span_min")
        span_max = maxcol.number_input("Máx °C", value=float(span_def[1]), step=0.5, format="%.1f",
                                       key=f"{key_prefix}_span_max")
    return load_palettes()[palette_name][0], span_min, span_max


def protocol_selectbox(key=None):
    """Seletor de protocolo de visualização (padrão 'Articular'). Retorna o nome escolhido."""
    names = list(PROTOCOLS)
    col = st.columns([2, 3])[0]  # ~40% da largura (barra 60% mais estreita)
    return col.selectbox("Protocolo de Visualização", names, index=names.index("Padrão Clínico"), key=key)


def _mpl_cmap(colorscale):
    """Converte uma colorscale plotly ([pos, hex]) em colormap matplotlib (para as imagens dos PDFs)."""
    return LinearSegmentedColormap.from_list("proto", [(pos, cor) for pos, cor in colorscale])

st.set_page_config(page_title="RELP Thermal Analysis — Análise de Imagem Térmica", layout="wide")

# Logo RELP (marca do APP, versão branca transparente) fixada no canto esquerdo em TODAS as telas.
# O Instituto Dr. da Dor (dona de tudo) segue como emissor nos PDFs e no bloco de suporte.
_ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
try:
    st.logo(os.path.join(_ASSETS_DIR, "relp_white.png"), size="large")
except Exception:
    pass  # [OFFLINE] logo ainda não empacotada no bundle

# Fundo: imagem "cérebro poligonal" (static/brain-bg.jpg, servida via enableStaticServing) sob um véu
# navy da marca RELP (#253254 → tons mais profundos), que mantém texto/widgets legíveis. Tipografia
# geométrica (Montserrat, aproxima o wordmark) nos títulos e título h1 com o gradiente da chama.
# Só aparência — nenhum cálculo/dado é afetado.
_APP_BG_CSS = """
<style>
/* Montserrat embutida localmente (offline) — ver injeção de assets/montserrat.css antes do render. */
.stApp {
    background:
        linear-gradient(160deg, rgba(37,50,84,0.82) 0%, rgba(29,40,68,0.86) 55%, rgba(18,26,46,0.92) 100%),
        url("app/static/brain-bg.jpg") center/cover fixed;
}
[data-testid="stHeader"] { background: transparent; }
h1, h2, h3 { font-family: 'Montserrat','Segoe UI',sans-serif; letter-spacing: .2px; }
h1 {
    text-align: center;  /* cabeçalho principal centralizado */
    color: #E77E3D;  /* fallback caso o navegador não suporte clip de gradiente */
    background: linear-gradient(90deg, #E77E3D 0%, #D53931 100%);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
}
/* Controles de análise (paleta/span/diferença): rótulos e valores ~20% maiores e campos mais altos.
   Escopo estável via classe st-key-rtactl* dos st.container(key="rtactl_..."). Só afeta esses blocos. */
div[class*="st-key-rtactl"] label,
div[class*="st-key-rtactl"] label p { font-size: 1.2rem !important; }
div[class*="st-key-rtactl"] input { font-size: 1.15rem !important; padding-top: .5rem; padding-bottom: .5rem; }
div[class*="st-key-rtactl"] div[data-baseweb="select"] > div { font-size: 1.15rem !important; min-height: 2.9rem; }
/* Rótulos de seção ("Imagens de temperatura" / "Mapa de Diferença") alinhados à identidade RELP. */
.rta-seclabel { font-family: 'Montserrat','Segoe UI',sans-serif; font-weight: 700; font-size: 1.18rem;
    border-left: 4px solid #E77E3D; padding-left: .55rem; margin: .6rem 0 .4rem; }
</style>
"""
# Fonte Montserrat embutida (base64, subset latin) — 100% offline, sem @import externo do Google.
try:
    with open(os.path.join(_ASSETS_DIR, "montserrat.css"), encoding="utf-8") as _mf:
        st.markdown("<style>" + _mf.read() + "</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass  # [OFFLINE] fonte Montserrat ainda não empacotada no bundle
st.markdown(_APP_BG_CSS, unsafe_allow_html=True)

# Safari iOS mata o WebSocket ao suspender a aba; na volta, o app fica preso em
# "Connecting..." indefinidamente. O script abaixo detecta desconexão sustentada
# (>8 s) e força reload da página, restaurando a sessão limpa.
_IOS_RECONNECT_JS = """
<script>
(function(){
    var dc=null, TH=8000, IV=2000;
    setInterval(function(){
        var w=document.querySelector('[data-testid="stStatusWidget"]');
        var bad=w&&(w.textContent.indexOf('Connecting')!==-1||w.textContent.indexOf('Error')!==-1);
        if(bad){if(!dc)dc=Date.now();else if(Date.now()-dc>TH)window.location.reload();}
        else dc=null;
    },IV);
})();
</script>
"""
st.markdown(_IOS_RECONNECT_JS, unsafe_allow_html=True)

# [OFFLINE] ── Autenticação REMOVIDA ─────────────────────────────────────────
# Versão iPad/offline: sem login. Blocos comentados para rastreabilidade.
# Para reativar, descomentar e restaurar imports de stauth/yaml/Hasher acima.
#
# _USERS_YAML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "auth", "users.yaml")
# _IDLE_TIMEOUT = 30 * 60
# with open(_USERS_YAML, encoding="utf-8") as _f:
#     _auth_config = yaml.safe_load(_f)
# authenticator = stauth.Authenticate(...)
# OWNER_EMAIL = "abedrdador@gmail.com"
# _MIN_PW = 6
# def _hash_pw(pwd): return Hasher.hash(pwd)
# def save_users(config): ...
# def _is_owner(email): ...
# def _active_admins(exclude=None): ...
# — idle-timeout check (referencia authenticator) —
# — authenticator.login() —
# — bloqueio de conta desativada —
# — tela de login + st.stop() —
# _user = _auth_config["credentials"]["usernames"][st.session_state["username"]]
# st.session_state["role"] = _user.get("role", "Operador")
# def _do_shutdown_now(): ...
# def _shutdown_control(): ...
# with st.sidebar: st.markdown(usuario/role); authenticator.logout(...)
# _shutdown_control()
# — troca obrigatória de senha provisória —
# — _pw_changed_ok success —
# ─────────────────────────────────────────────────────────────────────────────

st.title("RELP Thermal Analysis")


def load_thermal(uploaded):
    """Extrai o termograma (emissividade 0.98), cacheado por identidade do arquivo (nome+tamanho).

    Usa getvalue() (não consome o buffer) e só re-extrai quando o arquivo muda, para que os reruns
    do on_select="rerun" não reprocessem nem confundam a imagem exibida. Retorna None (e mostra erro) se falhar.
    """
    cache = st.session_state.setdefault("_thermal_cache", {})
    file_id = f"{uploaded.name}::{uploaded.size}"
    if file_id in cache:
        return cache[file_id]
    try:
        t = flyr.unpack(io.BytesIO(uploaded.getvalue()))
    except ValueError:
        st.error(
            f"'{uploaded.name}' não contém metadados térmicos FLIR — use um .jpg da câmera C2."
        )
        return None
    t = t.adjust_metadata(emissivity=EMISSIVITY)
    cache[file_id] = t
    return t


def heatmap(matrix, colorscale, zmin=None, zmax=None, grid=False):
    """Monta um heatmap plotly com hover em °C. zmin/zmax fixam a escala; grid sobrepõe grade 3x3."""
    fig = px.imshow(matrix, color_continuous_scale=colorscale, aspect="equal", zmin=zmin, zmax=zmax)
    # zsmooth: suavização bilinear APENAS na exibição do Plotly. Não altera a matriz nem o hover
    # (que segue mostrando %{z} da célula 80x60 real). Cálculos usam sempre a matriz crua.
    fig.update_traces(zsmooth="best", hovertemplate="x: %{x}<br>y: %{y}<br>%{z:.2f} °C<extra></extra>")
    fig.update_layout(coloraxis_colorbar_title="°C", margin=dict(l=0, r=0, t=0, b=0))
    if grid:
        h, w = matrix.shape
        line = dict(color="rgba(150,150,150,0.9)", width=1, dash="dot")
        for i in (1, 2):  # divide largura e altura em terços
            fig.add_vline(x=w * i / 3 - 0.5, line=line)
            fig.add_hline(y=h * i / 3 - 0.5, line=line)
    return fig


def native_render(uploaded):
    """Render 320x240 da própria câmera FLIR (imagem principal do JPEG: paleta/escala/MSX originais
    da captura). Cacheada por identidade do arquivo, como load_thermal, para não redecodificar a cada
    rerun do on_select. É a imagem exibida no modo Imagem Única (fiel ao que a câmera mostrou)."""
    cache = st.session_state.setdefault("_native_cache", {})
    fid = f"{uploaded.name}::{uploaded.size}"
    if fid not in cache:
        cache[fid] = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
    return cache[fid]


def native_figure(native_pil, celsius, grid=False):
    """Figura do modo Imagem Única: render NATIVO da câmera como fundo + heatmap TRANSPARENTE da
    matriz 80x60 por cima (colorscale alfa 0). O heatmap invisível carrega os dados: fornece o hover
    em °C e devolve a seleção de ROI já em coordenadas de matriz (0..w, 0..h) — o alinhamento é 1:1
    porque render nativo e matriz cobrem o MESMO campo de visão (razão 4x confirmada na investigação).
    Assim, todo o cálculo/ROI a jusante usa a matriz sem nenhuma conversão de escala."""
    h, w = celsius.shape
    transparent = [[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]]
    # px.imshow reaproveita o mesmo dimensionamento (aspect="equal", y invertido) já usado por heatmap();
    # a colorscale transparente torna o heatmap invisível, deixando ver o render nativo ao fundo.
    fig = px.imshow(celsius, color_continuous_scale=transparent, aspect="equal")
    fig.update_traces(hovertemplate="x: %{x}<br>y: %{y}<br>%{z:.2f} °C<extra></extra>")
    fig.add_layout_image(dict(
        source=native_pil, xref="x", yref="y", x=-0.5, y=-0.5, xanchor="left", yanchor="top",
        sizex=w, sizey=h, sizing="stretch", layer="below",
    ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(coloraxis_showscale=False, margin=dict(l=0, r=0, t=0, b=0))
    if grid:
        line = dict(color="rgba(255,255,255,0.6)", width=1, dash="dot")
        for i in (1, 2):  # divide largura e altura em terços (coords de matriz)
            fig.add_vline(x=w * i / 3 - 0.5, line=line)
            fig.add_hline(y=h * i / 3 - 0.5, line=line)
    return fig


def _enable_select_buttons(fig):
    """Habilita os botões Box/Lasso Select na modebar do heatmap. Um trace 'heatmap' puro não é
    'selecionável' e o Plotly esconde esses botões — mesmo com modeBarButtonsToAdd. Um trace scatter
    invisível torna o gráfico selecionável, fazendo os ícones aparecerem. Não afeta hover, escala,
    dados nem cálculo (mask_stats/_mask_from_selection leem só a região do arrasto, não pontos)."""
    fig.add_scatter(x=[0], y=[0], mode="markers", marker=dict(opacity=0),
                    hoverinfo="skip", showlegend=False)
    return fig


# Altura fixa (px) dos heatmaps nos modos de comparação: mantém "Antes"/"Depois" alinhados na mesma
# linha, independentemente da proporção da imagem carregada. Mantida próxima da altura natural
# (aspect="equal") para minimizar folga vertical sem distorcer a imagem.
_COMPARE_HEIGHT = 300

# Config dos heatmaps selecionáveis (modo Evolução): heatmap puro não traz Box/Lasso por padrão.
_SELECT_CONFIG = {"displayModeBar": True, "displaylogo": False,
                  "modeBarButtonsToAdd": ["select2d", "lasso2d"]}

# Centraliza a modebar do Plotly acima do gráfico (por padrão fica ancorada à direita). Injetado só
# no modo Evolução para não afetar os demais modos.
_MODEBAR_CENTER_CSS = """
<style>
[data-testid="stPlotlyChart"] .modebar-container { text-align: center !important; }
[data-testid="stPlotlyChart"] .modebar {
    left: 50% !important; right: auto !important; transform: translateX(-50%) !important;
}
</style>
"""


def _selection_region(event, w, h):
    """Extrai (X, Y, largura, altura) da seleção retangular do plotly (coords de dados). None se não houver."""
    try:
        boxes = event["selection"]["box"]
    except (TypeError, KeyError, IndexError):
        return None
    if not boxes:
        return None
    b = boxes[0]
    # o box pode vir como {"x":[x0,x1],"y":[y0,y1]} ou {"x0":..,"x1":..,"y0":..,"y1":..}
    xs = sorted(b["x"]) if "x" in b else sorted([b["x0"], b["x1"]])
    ys = sorted(b["y"]) if "y" in b else sorted([b["y0"], b["y1"]])
    x0 = int(round(min(max(xs[0], 0), w - 1)))          # canto superior esquerdo, com clamp
    y0 = int(round(min(max(ys[0], 0), h - 1)))
    largura = max(1, min(int(round(xs[-1] - xs[0])), w))  # dimensões, mínimo 1px
    altura = max(1, min(int(round(ys[-1] - ys[0])), h))
    return (x0, y0, largura, altura)


def _roi_outline(event, roi_type, w, h, rect=None):
    """Contorno (shapes plotly) da ROI corrente, para sobrepor na imagem 'Depois'. [] se não houver seleção.
    `rect` (x, y, largura, altura) força o contorno do Retângulo aos valores com ajuste-fino manual."""
    line = dict(color="rgba(0,200,255,0.95)", width=2)
    if roi_type == "Forma Livre":
        try:
            lassos = event["selection"]["lasso"]
        except (TypeError, KeyError):
            return []
        if not lassos:
            return []
        xs, ys = lassos[0].get("x") or [], lassos[0].get("y") or []
        if len(xs) < 3:
            return []
        path = "M " + " L ".join(f"{x},{y}" for x, y in zip(xs, ys)) + " Z"
        return [dict(type="path", path=path, line=line)]
    if roi_type == "Retângulo" and rect is not None:  # espelha o ajuste manual (mesma fonte do mask_stats)
        x0, y0, lw, lh = rect
        return [dict(type="rect", x0=x0, y0=y0, x1=x0 + lw, y1=y0 + lh, line=line)]
    reg = _selection_region(event, w, h)  # (x0, y0, largura, altura); segue a seleção ao vivo
    if not reg:
        return []
    x0, y0, lw, lh = reg
    shape = "circle" if roi_type == "Círculo" else "rect"  # 'circle' = elipse inscrita na caixa
    return [dict(type=shape, x0=x0, y0=y0, x1=x0 + lw, y1=y0 + lh, line=line)]


def window_stats(matrix, x, y, width=5, height=5):
    """Estatísticas de uma janela `width`×`height` em torno de (x=coluna, y=linha), com clamp nas bordas.
    Mantida como referência; os cálculos das ROIs usam mask_stats()."""
    h, w = matrix.shape
    rx, ry = width // 2, height // 2
    win = matrix[max(0, y - ry):min(h, y + ry + 1), max(0, x - rx):min(w, x + rx + 1)]
    return {
        "Máx°C": round(float(win.max()), 2),
        "Mín°C": round(float(win.min()), 2),
        "Méd°C": round(float(win.mean()), 2),
        "Amplitude°C": round(float(win.max() - win.min()), 2),
        "Desvio Padrão": round(float(win.std()), 2),
        "Variância": round(float(win.var()), 2),
    }


def mask_stats(matrix, mask):
    """Estatísticas de temperatura apenas sobre matrix[mask]. Retorna None se a máscara estiver vazia."""
    if mask is None:
        return None
    vals = matrix[mask]
    if vals.size == 0:
        return None
    return {
        "Máx°C": round(float(vals.max()), 2),
        "Mín°C": round(float(vals.min()), 2),
        "Méd°C": round(float(vals.mean()), 2),
        "Amplitude°C": round(float(vals.max() - vals.min()), 2),
        "Desvio Padrão": round(float(vals.std()), 2),
        "Variância": round(float(vals.var()), 2),
    }


def _roi_stats_caption(matrix, mask, titulo):
    """Mostra Máx/Mín/Méd da ROI selecionada (fonte ~1.2x, valores em negrito; uma linha).
    Placeholder se não há seleção."""
    s = mask_stats(matrix, mask)
    if s is None:
        st.markdown(
            f"<div style='font-size:1.2rem;opacity:0.7'><b>{titulo}</b> — "
            "desenhe uma ROI no mapa para ver as estatísticas.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div style='font-size:1.2rem'><b>{titulo}</b> — "
            f"Máx <b>{s['Máx°C']}°C</b> · Mín <b>{s['Mín°C']}°C</b> · Méd <b>{s['Méd°C']}°C</b></div>",
            unsafe_allow_html=True,
        )


def _rect_mask(x, y, width, height, w, h):
    """Máscara retangular booleana (h,w) com canto superior esquerdo (x,y) e tamanho width×height, com clamp."""
    mask = np.zeros((h, w), dtype=bool)
    mask[max(0, y):min(h, y + height), max(0, x):min(w, x + width)] = True
    return mask


def _lasso_npoints(event):
    """Número de vértices do contorno (lasso) na seleção, ou 0."""
    try:
        lassos = event["selection"]["lasso"]
    except (TypeError, KeyError):
        return 0
    if not lassos:
        return 0
    return len(lassos[0].get("x") or [])


def _mask_from_selection(event, roi_type, w, h):
    """Constrói a máscara booleana (h,w) da ROI conforme o tipo. None se não houver seleção."""
    try:
        sel = event["selection"]
    except (TypeError, KeyError):
        return None
    yy, xx = np.mgrid[0:h, 0:w]  # grades de coordenadas da matriz

    if roi_type == "Forma Livre":
        lassos = sel.get("lasso") or []
        if not lassos:
            return None
        xs, ys = lassos[0].get("x") or [], lassos[0].get("y") or []
        if len(xs) < 3:
            return None
        poly = np.column_stack([xs, ys])
        inside = Path(poly).contains_points(np.column_stack([xx.ravel(), yy.ravel()]))
        return inside.reshape(h, w)

    boxes = sel.get("box") or []
    if not boxes:
        return None
    b = boxes[0]
    bxs = sorted(b["x"]) if "x" in b else sorted([b["x0"], b["x1"]])
    bys = sorted(b["y"]) if "y" in b else sorted([b["y0"], b["y1"]])
    x0, x1 = max(0.0, min(bxs[0], w - 1)), max(0.0, min(bxs[-1], w - 1))
    y0, y1 = max(0.0, min(bys[0], h - 1)), max(0.0, min(bys[-1], h - 1))

    if roi_type == "Círculo":  # elipse inscrita na caixa
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rx, ry = max((x1 - x0) / 2, 0.5), max((y1 - y0) / 2, 0.5)
        return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0

    mask = np.zeros((h, w), dtype=bool)  # Retângulo
    mask[int(round(y0)):int(round(y1)) + 1, int(round(x0)):int(round(x1)) + 1] = True
    return mask


ROI_TYPES = ["Retângulo", "Círculo", "Forma Livre"]
# Dica visual por tipo: qual ícone da modebar do plotly ativar antes de arrastar.
_ROI_MODEBAR_HINT = {
    "Retângulo": "🖱️ Clique no ícone **Box Select** (retângulo tracejado ⬚) na barra acima do mapa e arraste para desenhar o retângulo.",
    "Círculo": "🖱️ Clique no ícone **Box Select** (retângulo tracejado ⬚) na barra acima do mapa e arraste; o círculo é inscrito na caixa.",
    "Forma Livre": "🖱️ Clique no ícone **Lasso Select** (laço ⬯) na barra acima do mapa e desenhe o contorno segurando o clique.",
}


def _latin(s):
    """Sanitiza texto para as fontes core do fpdf2 (latin-1)."""
    return str(s).encode("latin-1", "replace").decode("latin-1")


def _pdf_footer(pdf, report, font, unicode_ok):
    """Rodapé com dados do profissional/clínica e logo (≤150x50px). `report` é o dict de config."""
    report = report or {}
    conv = (lambda s: s) if unicode_ok else _latin
    logo_path = report.get("logo_path")
    if logo_path:
        try:
            iw, ih = Image.open(logo_path).size  # já limitado a 150x50px na config
            pdf.image(logo_path, x=10, y=pdf.h - 10 - ih * 25.4 / 96.0, w=iw * 25.4 / 96.0)  # px->mm @96dpi
        except Exception:
            pass
    parts = [report.get("nome") or ""]
    if report.get("registro"):
        parts.append("Registro: " + report["registro"])
    if report.get("clinica"):
        parts.append(report["clinica"])
    line = "   |   ".join(p for p in parts if p)
    pdf.set_y(-12)
    pdf.set_font(font, "", 9)
    pdf.cell(0, 8, conv(line), align="C")


# Navy da marca RELP (VISUAL-ID) para títulos dos PDFs.
_BRAND_NAVY = (37, 50, 84)


def _img_no_icc(path):
    """Abre imagem, descarta ICC profile em memória, devolve BytesIO para fpdf2."""
    img = Image.open(path)
    clean = Image.frombytes(img.mode, img.size, img.tobytes())
    buf = io.BytesIO()
    clean.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _pdf_brand_header(pdf):
    """Cabeçalho de marca dos PDFs: Instituto (dona) à esquerda, RELP (app) à direita.
    Só imagens — não toca em dados. Retorna o Y (mm) para seguir abaixo do cabeçalho."""
    top = 8
    y_after = top
    inst = os.path.join(_ASSETS_DIR, "Instituto.png")
    if os.path.exists(inst):
        iw, ih = Image.open(inst).size
        w = 40
        pdf.image(_img_no_icc(inst), x=10, y=top, w=w)
        y_after = max(y_after, top + w * ih / iw)
    relp = os.path.join(_ASSETS_DIR, "relp_color.png")
    if os.path.exists(relp):
        rw, rh = Image.open(relp).size
        w = 52
        pdf.image(_img_no_icc(relp), x=pdf.w - 10 - w, y=top + 2, w=w)
        y_after = max(y_after, top + 2 + w * rh / rw)
    return y_after + 4


def build_pdf(celsius, points, protocolo, zmin, zmax, patient_name="", session_date="", report=None):
    """Gera o relatório PDF (bytes) com imagem térmica, tabela de pontos e data/hora."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(celsius, cmap=_mpl_cmap(PROTOCOLS[protocolo]), vmin=zmin, vmax=zmax,
                   interpolation="bicubic")  # suavização só visual; dados de °C inalterados
    ax.axis("off")
    fig.colorbar(im, ax=ax, label="°C")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        fig.savefig(tmp.name, dpi=120, bbox_inches="tight")
    plt.close(fig)

    pdf = FPDF()
    pdf.add_page()
    pdf.set_y(_pdf_brand_header(pdf))
    pdf.set_text_color(*_BRAND_NAVY)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, _latin("RELP Thermal Analysis - Relatorio de Analise"), ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, _latin("Paciente: " + (patient_name or "-")), ln=True)
    pdf.cell(0, 8, _latin("Data da Sessao: " + (session_date or "-")), ln=True)
    pdf.cell(0, 8, _latin("Gerado em: " + datetime.now().strftime("%d/%m/%Y %H:%M:%S")), ln=True)
    pdf.cell(0, 8, _latin("Protocolo de Visualizacao: " + protocolo), ln=True)
    pdf.ln(2)
    pdf.image(tmp.name, w=120)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, _latin("Pontos marcados"), ln=True)
    pdf.set_font("Helvetica", "", 9)
    if points:
        cols = ["Nome", "Tipo", "X", "Y", "Máx°C", "Mín°C", "Méd°C", "Amplitude°C", "Desvio Padrão", "Variância"]
        widths = [28, 22, 9, 9, 16, 16, 16, 20, 20, 18]
        for c, wd in zip(cols, widths):
            pdf.cell(wd, 7, _latin(c), border=1)
        pdf.ln()
        for p in points:
            for c, wd in zip(cols, widths):
                pdf.cell(wd, 7, _latin(p.get(c, "-")), border=1)
            pdf.ln()
        if len(points) >= 2:
            delta = points[0]["Méd°C"] - points[1]["Méd°C"]
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 7, _latin(f"Delta T1-T2: {delta:+.2f} °C"), ln=True)
    else:
        pdf.cell(0, 7, _latin("Nenhum ponto marcado."), ln=True)

    _pdf_footer(pdf, report, "Helvetica", False)
    return bytes(pdf.output())


def _matrix_png(matrix, cmap):
    """Renderiza uma matriz de temperatura em PNG temporário (para embutir em PDF). Retorna o caminho."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap=cmap, interpolation="bicubic")  # suavização só visual; °C inalterados
    ax.axis("off")
    fig.colorbar(im, ax=ax, label="°C")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        fig.savefig(tmp.name, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return tmp.name


def build_laudo_pdf(m1, m2, points, patient_name, protocolo, session_date="", report=None):
    """Gera o laudo PDF (bytes) de evolução térmica, em linguagem voltada ao paciente."""
    cmap = _mpl_cmap(PROTOCOLS[protocolo])
    png1, png2 = _matrix_png(m1, cmap), _matrix_png(m2, cmap)

    pdf = FPDF()
    pdf.add_font("DejaVu", "", os.path.join(_FONT_DIR, "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf"))
    pdf.add_page()
    # Cabeçalho de marca: Instituto (dona) à esquerda + RELP (app) à direita, sobre o fundo branco.
    pdf.set_y(_pdf_brand_header(pdf))
    pdf.set_text_color(*_BRAND_NAVY)
    pdf.set_font("DejaVu", "B", 15)
    pdf.cell(0, 10, "Avaliação Termográfica", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("DejaVu", "", 10)
    pdf.cell(0, 7, "Paciente: " + (patient_name or "—"), ln=True)
    pdf.cell(0, 7, "Data da Sessão: " + (session_date or "—"), ln=True)
    pdf.cell(0, 7, "Gerado em: " + datetime.now().strftime("%d/%m/%Y %H:%M:%S"), ln=True)
    pdf.cell(0, 7, "Protocolo de Visualização: " + protocolo, ln=True)
    pdf.ln(2)

    y = pdf.get_y()
    pdf.set_font("DejaVu", "B", 10)
    pdf.set_xy(10, y)
    pdf.cell(90, 6, "Antes", align="C")
    pdf.set_xy(110, y)
    pdf.cell(90, 6, "Depois", align="C")
    pdf.image(png1, x=10, y=y + 7, w=90)
    pdf.image(png2, x=110, y=y + 7, w=90)
    pdf.set_y(y + 7 + 78)

    pdf.set_font("DejaVu", "B", 12)
    pdf.cell(0, 8, "Pontos avaliados", ln=True)
    pdf.set_font("DejaVu", "", 8)
    keys = ["Nome", "Tipo", "Temp. Antes °C", "Temp. Depois °C", "ΔT °C", "Variação %", "Variância Antes", "Variância Depois"]
    headers = ["Nome", "Tipo", "Antes °C", "Depois °C", "ΔT °C", "Var. %", "σ² Antes", "σ² Depois"]
    widths = [26, 22, 24, 24, 18, 16, 24, 24]
    if points:
        for hd, wd in zip(headers, widths):
            pdf.cell(wd, 7, hd, border=1)
        pdf.ln()
        for p in points:
            for k, wd in zip(keys, widths):
                pdf.cell(wd, 7, str(p.get(k, "—")), border=1)
            pdf.ln()
        avg_dt = float(np.mean([p["ΔT °C"] for p in points]))
        avg_pct = float(np.mean([p["Variação %"] for p in points]))
        sentido = "aumento" if avg_dt > 0 else "redução"
        pdf.ln(3)
        pdf.set_font("DejaVu", "", 10)
        pdf.multi_cell(0, 6, (
            f"Em média, a região analisada apresentou {sentido} de "
            f"{abs(avg_dt):.2f}°C ({abs(avg_pct):.1f}%) após a sessão de Reload Proprioceptivo."
        ))
    else:
        pdf.cell(0, 7, "Nenhum ponto avaliado.", ln=True)

    _pdf_footer(pdf, report, "DejaVu", True)
    return bytes(pdf.output())


def build_assimetria_pdf(m1, m2, diff, max_abs, delta_min, delta_avg, delta_max,
                          assimetria_relevante, colorscale, span_min, span_max,
                          diff_delta, label1, label2,
                          patient_name="", session_date="", report=None):
    """Gera o laudo PDF (bytes) de assimetria contralateral com as métricas globais."""
    cmap_img = _mpl_cmap(colorscale)

    def _render(matrix, cmap, vmin, vmax):
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bicubic")
        ax.axis("off")
        fig.colorbar(im, ax=ax, label="°C")
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            fig.savefig(tmp.name, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return tmp.name

    png1     = _render(m1,   cmap_img,        span_min,    span_max)
    png2     = _render(m2,   cmap_img,        span_min,    span_max)
    png_diff = _render(diff, plt.cm.RdBu_r,  -diff_delta,  diff_delta)

    pdf = FPDF()
    pdf.add_font("DejaVu", "",  os.path.join(_FONT_DIR, "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf"))
    pdf.add_page()
    pdf.set_y(_pdf_brand_header(pdf))
    pdf.set_text_color(*_BRAND_NAVY)
    pdf.set_font("DejaVu", "B", 15)
    pdf.cell(0, 10, "RELP Thermal Analysis — Laudo de Assimetria Contralateral", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("DejaVu", "", 10)
    pdf.cell(0, 7, "Paciente: "       + (patient_name or "—"), ln=True)
    pdf.cell(0, 7, "Data da Sessão: " + (session_date or "—"), ln=True)
    pdf.cell(0, 7, "Gerado em: "      + datetime.now().strftime("%d/%m/%Y %H:%M:%S"), ln=True)
    pdf.ln(2)

    # Linha D / E lado a lado
    y = pdf.get_y()
    pdf.set_font("DejaVu", "B", 10)
    pdf.set_xy(10,  y); pdf.cell(90, 6, label1, align="C")
    pdf.set_xy(110, y); pdf.cell(90, 6, label2, align="C")
    pdf.image(png1, x=10,  y=y + 7, w=90)
    pdf.image(png2, x=110, y=y + 7, w=90)
    pdf.set_y(y + 7 + 78)

    # Mapa de diferença centralizado
    pdf.set_font("DejaVu", "B", 10)
    pdf.cell(0, 6, "Mapa de Diferença (ΔT = " + label1 + " − " + label2 + ")",
             align="C", ln=True)
    y2 = pdf.get_y()
    pdf.image(png_diff, x=60, y=y2 + 2, w=90)
    pdf.set_y(y2 + 2 + 78)
    pdf.ln(4)

    # Bloco de métricas
    pdf.set_font("DejaVu", "B", 12)
    pdf.cell(0, 8, "Métricas de Assimetria", ln=True)
    pdf.set_font("DejaVu", "", 10)
    pdf.cell(0, 7, f"Diferença Máxima Absoluta: {max_abs:.2f} °C", ln=True)
    pdf.cell(0, 7, f"ΔT Mínimo: {delta_min:+.2f} °C", ln=True)
    pdf.cell(0, 7, f"ΔT Médio:  {delta_avg:+.2f} °C", ln=True)
    pdf.cell(0, 7, f"ΔT Máximo: {delta_max:+.2f} °C", ln=True)
    pdf.ln(3)
    pdf.set_font("DejaVu", "B", 10)
    if assimetria_relevante:
        pdf.set_text_color(180, 0, 0)
        pdf.multi_cell(0, 7, (
            f"Assimetria relevante detectada: ΔT de {max_abs:.2f}°C "
            "(referência clínica: ΔT ≥ 0,5°C — "
            "literatura de meta-análise)."
        ))
    else:
        pdf.set_text_color(0, 120, 0)
        pdf.cell(0, 7, "Sem assimetria clinicamente relevante (ΔT < 0,5°C).", ln=True)
    pdf.set_text_color(0, 0, 0)

    _pdf_footer(pdf, report, "DejaVu", True)
    return bytes(pdf.output())


def resize_to(matrix, shape):
    """Redimensiona uma matriz de temperatura (float) para `shape` = (linhas, colunas)."""
    h, w = shape
    img = Image.fromarray(matrix.astype("float32")).resize((w, h), Image.BILINEAR)
    return np.asarray(img)


def report_config():
    """Barra lateral com os dados do profissional/clínica e logo, usados no rodapé dos PDFs."""
    st.sidebar.header("Configuração do Relatório")
    nome = st.sidebar.text_input("Nome do Profissional", value="Dr. Abe", key="prof_nome")
    registro = st.sidebar.text_input("Registro (opcional)", key="prof_registro")
    clinica = st.sidebar.text_input("Nome da Clínica", value="Instituto Dr. da Dor", key="prof_clinica")
    logo = st.sidebar.file_uploader("Logo (opcional)", type=["png", "jpg", "jpeg"], key="prof_logo")
    logo_path = None
    if logo is not None:
        img = Image.open(logo).convert("RGBA")
        img.thumbnail((150, 50))  # no máximo 150x50px, preservando proporção
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as t:
            img.save(t.name)
            logo_path = t.name
    return {"nome": nome, "registro": registro, "clinica": clinica, "logo_path": logo_path}


def image_config():
    """Sidebar — 'Configuração de Imagens': mostra/oculta cada Padrão de Análise no seletor do modo
    Imagem Única. Persistência global em palette_visibility.json {chave_interna: bool}. Lista SEMPRE
    as 21 (independe da visibilidade), para sempre permitir reexibir. Só visibilidade — nunca remove
    a paleta do JSON/carregamento."""
    vis = load_visibility()
    with st.sidebar.expander("Configuração de Imagens"):
        st.caption("Padrões de Análise no seletor · 🟢 visível (clique p/ ocultar) · 🔴 oculta (clique p/ mostrar)")
        grid = st.columns(2)
        for i, key in enumerate(ENABLED_PALETTES):
            shown = vis.get(key, True)
            dot = "🟢" if shown else "🔴"
            if grid[i % 2].button(f"{dot} {palette_label(key)}", key=f"vis_{key}",
                                  use_container_width=True):
                vis[key] = not shown
                save_visibility(vis)
                st.rerun()


def my_account():
    """Autoatendimento: qualquer usuário logado troca a PRÓPRIA senha (Regra: o dono nunca fica preso).
    Só gestão de acesso — não toca em cálculos/paletas/PDFs."""
    email = st.session_state["username"]
    with st.sidebar.expander("Minha conta"):
        st.caption(f"{st.session_state['name']} · {email}")
        with st.form("my_pw_form", clear_on_submit=True):
            p0 = st.text_input("Senha atual", type="password")
            p1 = st.text_input("Nova senha", type="password")
            p2 = st.text_input("Confirmar nova senha", type="password")
            ok = st.form_submit_button("Alterar minha senha")
        if ok:
            u = _auth_config["credentials"]["usernames"][email]
            if not Hasher.check_pw(p0, u["password"]):
                st.error("Senha atual incorreta. Se esqueceu, peça ao administrador para redefinir.")
            elif len(p1) < _MIN_PW:
                st.error(f"A nova senha deve ter ao menos {_MIN_PW} caracteres.")
            elif p1 != p2:
                st.error("As senhas não coincidem.")
            else:
                u["password"] = _hash_pw(p1)
                u["must_change_password"] = False
                save_users(_auth_config)
                st.success("Senha alterada com sucesso.")


def users_config():
    """Sidebar (admin-only) — CRUD de usuários. Travas inegociáveis: o dono nunca é desativado,
    rebaixado ou excluído (dupla trava e-mail/`protected`); nunca deixar o sistema sem Administrador
    ativo; confirmação em 2 passos para excluir. Só gestão de acesso — análise térmica intocada."""
    users = _auth_config["credentials"]["usernames"]
    me = st.session_state["username"]
    with st.sidebar.expander("Configuração de Usuários"):
        st.caption("Gestão de contas · restrito a Administradores")

        # ---- Criar novo usuário ----
        with st.form("user_create", clear_on_submit=True):
            st.markdown("**Novo usuário**")
            n_name = st.text_input("Nome")
            n_email = st.text_input("E-mail")
            n_pw = st.text_input("Senha inicial", type="password")
            n_role = st.selectbox("Papel", ["Operador", "Administrador"])
            n_active = st.checkbox("Ativo", value=True)
            create = st.form_submit_button("Criar usuário")
        if create:
            em = (n_email or "").strip().lower()
            if not n_name.strip() or not em or not n_pw:
                st.error("Preencha nome, e-mail e senha inicial.")
            elif "@" not in em or "." not in em.split("@")[-1]:
                st.error("Informe um e-mail válido (ex.: nome@dominio.com).")
            elif em in users:
                st.error("Já existe um usuário com esse e-mail. Edite-o abaixo ou use outro e-mail.")
            elif len(n_pw) < _MIN_PW:
                st.error(f"A senha inicial deve ter ao menos {_MIN_PW} caracteres.")
            else:
                users[em] = {"email": em, "name": n_name.strip(), "password": _hash_pw(n_pw),
                             "role": n_role, "active": n_active,
                             "must_change_password": True, "protected": False}
                save_users(_auth_config)
                st.success(f"Usuário {em} criado (senha provisória: troca no 1º acesso).")
                st.rerun()

        st.divider()
        st.markdown("**Usuários cadastrados**")
        for em, u in list(users.items()):
            owner = _is_owner(em)
            status = "🟢 ativo" if u.get("active", True) else "🔴 inativo"
            st.markdown(f"**{u.get('name', '?')}**{' 🛡️ dono' if owner else ''} · "
                        f"{u.get('role', '?')} · {status}  \n`{em}`")
            c_name = st.text_input("Nome", value=u.get("name", ""), key=f"un_{em}")
            if owner:
                st.caption("Papel: Administrador · conta do dono (protegida — não desativável/excluível).")
                new_role, new_active = "Administrador", True
            else:
                new_role = st.selectbox("Papel", ["Operador", "Administrador"],
                                        index=0 if u.get("role") == "Operador" else 1, key=f"ur_{em}")
                new_active = st.checkbox("Ativo", value=u.get("active", True), key=f"ua_{em}")
            rp = st.text_input("Nova senha (redefinir)", type="password", key=f"urp_{em}")
            b1, b2 = st.columns(2)
            save_clicked = b1.button("Salvar", key=f"usave_{em}", use_container_width=True)
            reset_clicked = b2.button("Redefinir senha", key=f"ureset_{em}", use_container_width=True)
            if save_clicked:
                loses_admin = (u.get("role") == "Administrador" and u.get("active", True)
                               and (new_role != "Administrador" or not new_active)
                               and not _active_admins(exclude=em))
                if loses_admin:
                    st.error("Não é possível: isto deixaria o sistema sem nenhum Administrador ativo.")
                elif em == me and not new_active:
                    st.error("Você não pode desativar a própria conta em uso.")
                else:
                    u["name"] = c_name.strip() or u["name"]
                    u["role"], u["active"] = new_role, new_active
                    save_users(_auth_config)
                    st.success("Alterações salvas.")
                    st.rerun()
            if reset_clicked:
                if len(rp) < _MIN_PW:
                    st.error(f"A nova senha deve ter ao menos {_MIN_PW} caracteres.")
                else:
                    u["password"] = _hash_pw(rp)
                    u["must_change_password"] = True
                    save_users(_auth_config)
                    st.success("Senha redefinida (provisória — troca no próximo acesso).")
                    st.rerun()
            if not owner:
                conf = st.checkbox("Confirmar exclusão", key=f"udelc_{em}")
                if st.button("Excluir usuário", key=f"udel_{em}", use_container_width=True,
                             disabled=not conf):
                    if em == me:
                        st.error("Você não pode excluir a própria conta em uso.")
                    elif (u.get("role") == "Administrador" and u.get("active", True)
                          and not _active_admins(exclude=em)):
                        st.error("Não é possível: isto deixaria o sistema sem Administrador ativo.")
                    else:
                        del users[em]
                        save_users(_auth_config)
                        st.success(f"Usuário {em} removido.")
                        st.rerun()
            st.divider()


def single_mode():
    # aplica auto-escala pendente ANTES de instanciar os widgets de escala (evita erro de session_state)
    if "_auto_scale" in st.session_state:
        st.session_state["zmin_single"], st.session_state["zmax_single"] = st.session_state.pop("_auto_scale")

    uploaded = st.file_uploader("Envie uma imagem .jpg da câmera FLIR C2", type=["jpg", "jpeg"])
    if uploaded is None:
        return

    thermal = load_thermal(uploaded)
    if thermal is None:
        return
    celsius = thermal.celsius
    h, w = celsius.shape

    proto_col, smin_col, smax_col, auto_col = st.columns([2, 1, 1, 1])
    with proto_col:
        protocolo = protocol_selectbox()
    zmin = smin_col.number_input("Temp. mín. da escala (°C)", value=None, format="%.1f", key="zmin_single")
    zmax = smax_col.number_input("Temp. máx. da escala (°C)", value=None, format="%.1f", key="zmax_single")
    auto_col.write("")
    if auto_col.button("Auto-escala"):
        st.session_state["_auto_scale"] = (round(float(celsius.min()), 1), round(float(celsius.max()), 1))
        st.rerun()

    grade = st.checkbox("Mostrar grade de referência", value=False)
    # Refinamento 1: liga/desliga a coluna da foto óptica (privacidade / foco no mapa). Padrão: ligado.
    show_foto = st.toggle("Mostrar foto visível", value=True, key="show_foto_single",
                          help="Desligue para privacidade do paciente ou para focar no mapa térmico.")
    roi_type = st.radio("Tipo de ROI", ROI_TYPES, horizontal=True, key="roi_single")

    # Exibição: imagem fiel da câmera OU reprocessamento da matriz com os Padrões de Análise.
    # A paleta/span são 100% de exibição — celsius cru segue sendo a única fonte dos cálculos.
    display_mode = st.radio(
        "Exibição da imagem térmica",
        ["Câmera (nativa)", "Padrões de Análise"],
        horizontal=True, key="display_mode_single",
    )
    palette_name = span_min = span_max = None
    vf_mode = display_mode.startswith("Padrões")
    if vf_mode:
        vis = load_visibility()
        visible_keys = [k for k in ENABLED_PALETTES if vis.get(k, True)]  # ausente = visível
        span_def = next(iter(load_palettes().values()))[1]  # (min, max) padrão global do JSON (25, 38)
        if visible_keys:
            with st.container(key="rtactl_pal_single"):
                pcol, mincol, maxcol, _sp = st.columns([3, 2, 2, 3])
                # options = chaves internas; format_func só troca o RÓTULO exibido
                palette_name = pcol.selectbox("Padrão de Análise", visible_keys, format_func=palette_label,
                                              key="palette_single")
                span_min = mincol.number_input("Mín °C", value=float(span_def[0]), step=0.5, format="%.1f",
                                               key="vf_span_min_single")
                span_max = maxcol.number_input("Máx °C", value=float(span_def[1]), step=0.5, format="%.1f",
                                               key="vf_span_max_single")
        else:
            st.warning("Nenhuma paleta ativa — mostre ao menos uma na **Configuração de Imagens** (barra lateral).")
    # Refinamento 3: a gerência de visibilidade foi para a sidebar (image_config / "Configuração de
    # Imagens"). Aqui fica só o seletor da paleta atual, que já lista apenas as visíveis (visible_keys).

    sel_event = None
    if show_foto:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Foto visível")
            st.image(thermal.optical_pil, use_container_width=True)
    else:
        col2 = st.columns([1, 2, 1])[1]  # foto oculta: mapa térmico centralizado
    with col2:
        fig = None
        if vf_mode and not palette_name:  # modo Padrões de Análise mas todas ocultas
            st.subheader("Imagem térmica (Padrões de Análise)")
            st.warning("Nenhuma paleta ativa — mostre ao menos uma na **Configuração de Imagens** (barra lateral) para reprocessar a imagem.")
        elif palette_name:
            st.subheader("Imagem térmica (Padrões de Análise)")
            st.caption(
                f"Matriz térmica 80×60 reprocessada com o padrão **{palette_label(palette_name)}**, span "
                f"{span_min:.1f}–{span_max:.1f} °C. Fora do span, satura nas cores extremas da paleta. "
                "Exibição suavizada (zsmooth); os cálculos usam a matriz crua."
            )
            st.info(_ROI_MODEBAR_HINT[roi_type])
            colorscale = load_palettes()[palette_name][0]
            fig = heatmap(celsius, colorscale, span_min, span_max, grade)  # zmin/zmax = span → clamp nas pontas
            # altura explícita (colorbar+aspect equal) + rótulo do padrão na barra de cores
            fig.update_layout(height=380, coloraxis_colorbar_title=palette_label(palette_name))
        else:
            st.subheader("Imagem térmica (câmera)")
            st.caption(
                "Render nativo da FLIR C2 — paleta e escala de °C originais da captura. A barra de "
                "temperatura à direita e o logo fazem parte da imagem da câmera; desenhe a ROI sobre a anatomia."
            )
            st.info(_ROI_MODEBAR_HINT[roi_type])
            fig = native_figure(native_render(uploaded), celsius, grade)
        if fig is not None:
            _enable_select_buttons(fig)  # sem isto, o Plotly esconde Box/Lasso Select
            fig.update_layout(dragmode=("lasso" if roi_type == "Forma Livre" else "select"))
            # key inclui roi_type + modo: recria o componente ao trocar, ativando o ícone certo da modebar
            sel_event = st.plotly_chart(
                fig, use_container_width=True, on_select="rerun",
                key=f"thermal_select_single_{roi_type}_{'vf' if palette_name else 'cam'}",
                config={"displayModeBar": True, "displaylogo": False,
                        "modeBarButtonsToAdd": ["select2d", "lasso2d"]},  # heatmap não traz seleção por padrão
            )

    st.subheader("Estatísticas de temperatura")
    a, b, c = st.columns(3)
    a.metric("Mínima", f"{celsius.min():.2f} °C")
    b.metric("Máxima", f"{celsius.max():.2f} °C")
    c.metric("Média", f"{celsius.mean():.2f} °C")

    # --- Painel de medição multi-ponto (ROI por tipo) ---
    st.subheader("Pontos de interesse (desenhe a ROI sobre o mapa)")
    st.session_state.setdefault("points", [])
    nome = st.text_input("Nome do ponto", placeholder="ex: Joelho D")

    mask, info, row_xy = None, "", {}
    if roi_type == "Retângulo":
        # os campos manuais são semeados pela seleção do mouse (canto sup. esq. + tamanho)
        st.session_state.setdefault("man_x_single", w // 2)
        st.session_state.setdefault("man_y_single", h // 2)
        st.session_state.setdefault("man_w_single", 5)
        st.session_state.setdefault("man_h_single", 5)
        box = _selection_region(sel_event, w, h)
        if box and st.session_state.get("_last_box_single") != box:
            st.session_state["_last_box_single"] = box
            (st.session_state["man_x_single"], st.session_state["man_y_single"],
             st.session_state["man_w_single"], st.session_state["man_h_single"]) = box
        with st.expander("Ajuste fino manual (avançado)", expanded=False):
            x = st.number_input("X (coluna)", min_value=0, max_value=w - 1, step=1, key="man_x_single")
            y = st.number_input("Y (linha)", min_value=0, max_value=h - 1, step=1, key="man_y_single")
            largura = st.number_input("Largura (px)", min_value=1, max_value=w, step=1, key="man_w_single")
            altura = st.number_input("Altura (px)", min_value=1, max_value=h, step=1, key="man_h_single")
        mask = _rect_mask(int(x), int(y), int(largura), int(altura), w, h)
        info = f"Retângulo, X={int(x)}, Y={int(y)}, {int(largura)}x{int(altura)} px"
        row_xy = {"X": int(x), "Y": int(y)}
    elif roi_type == "Círculo":
        mask = _mask_from_selection(sel_event, "Círculo", w, h)
        reg = _selection_region(sel_event, w, h)
        if reg:
            info = f"Círculo, X={reg[0]}, Y={reg[1]}, {reg[2]}x{reg[3]} px"
            row_xy = {"X": reg[0], "Y": reg[1]}
    else:  # Forma Livre
        mask = _mask_from_selection(sel_event, "Forma Livre", w, h)
        npts = _lasso_npoints(sel_event)
        if npts:
            info = f"Forma Livre, {npts} pontos de contorno"

    st.info(f"ROI selecionada: {info}" if info else "Nenhuma ROI desenhada ainda.")
    if st.button("Adicionar ponto"):
        stats = mask_stats(celsius, mask)
        if stats is None:
            st.error("A ROI selecionada está vazia ou não foi desenhada. Desenhe a região sobre o mapa.")
        else:
            row = {"Nome": nome or f"Ponto {len(st.session_state['points']) + 1}", "Tipo": roi_type, **row_xy}
            row.update(stats)
            st.session_state["points"].append(row)

    if st.session_state["points"]:
        df = pd.DataFrame(st.session_state["points"])
        st.dataframe(df, use_container_width=True)
        pts = st.session_state["points"]
        if len(pts) >= 2:
            st.metric("Delta (T1 − T2)", f"{pts[0]['Méd°C'] - pts[1]['Méd°C']:+.2f} °C")
            st.caption("T1 = 1º ponto adicionado · T2 = 2º ponto adicionado (média de cada janela)")
        cclear, ccsv = st.columns(2)
        if cclear.button("Limpar pontos"):
            st.session_state["points"] = []
            st.rerun()
        ccsv.download_button(
            "Baixar CSV", df.to_csv(index=False).encode("utf-8"),
            "pontos_termografia.csv", "text/csv",
        )
    else:
        st.caption("Nenhum ponto adicionado ainda.")

    # --- Histograma de temperaturas ---
    st.subheader("Distribuição de temperaturas")
    hist = px.histogram(x=celsius.flatten(), nbins=40, labels={"x": "Temperatura (°C)"})
    hist.update_layout(yaxis_title="Frequência (pixels)", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(hist, use_container_width=True)

    # --- Exportação PDF ---
    st.download_button(
        "Exportar PDF",
        build_pdf(celsius, st.session_state["points"], protocolo, zmin, zmax,
                  st.session_state.get("patient_name", ""), st.session_state.get("session_date", ""),
                  st.session_state.get("report_cfg")),
        "relatorio_termografia.pdf", "application/pdf",
    )


def comparison_mode(mode, label1, label2):
    """Modo de comparação de duas imagens. `mode` ∈ {'assimetria', 'evolucao'}."""
    c1, c2 = st.columns(2)
    with c1:
        up1 = st.file_uploader(label1, type=["jpg", "jpeg"], key=f"{mode}_1")
    with c2:
        up2 = st.file_uploader(label2, type=["jpg", "jpeg"], key=f"{mode}_2")

    if up1 is None or up2 is None:
        st.info("Envie as duas imagens para comparar.")
        return

    t1, t2 = load_thermal(up1), load_thermal(up2)
    if t1 is None or t2 is None:
        return
    m1, m2 = t1.celsius, t2.celsius

    if m1.shape != m2.shape:
        target = max(m1.shape, m2.shape, key=lambda s: s[0] * s[1])
        st.warning(
            f"Resoluções diferentes ({m1.shape} vs {m2.shape}). "
            f"Redimensionando a menor para {target} antes de comparar."
        )
        if m1.shape != target:
            m1 = resize_to(m1, target)
        if m2.shape != target:
            m2 = resize_to(m2, target)

    grade = st.checkbox("Mostrar grade de referência", value=False, key=f"{mode}_grid")

    diff = m1 - m2  # mantido para as métricas de ΔT (no modo Evolução não é mais renderizado como figura)

    # A/B: Padrões de Análise — paleta única + span único (Mín/Máx °C) para AS DUAS imagens de
    # temperatura (corrige o auto-escala independente anterior). Só exibição; nenhum cálculo muda.
    _section_label("Imagens de temperatura")
    colorscale, span_min, span_max = analysis_palette_controls(mode)
    if colorscale is None:  # nenhuma paleta visível: aviso já exibido, não há como renderizar os mapas
        return

    if mode == "assimetria":  # 3 colunas (D/E/Diferença) + métricas com sinal (cálculos inalterados)
        # C: a Diferença (ΔT) usa paleta divergente DEDICADA (azul↔branco↔vermelho) com span PRÓPRIO e
        # simétrico [−Δ, +Δ]. Controle em bloco separado, para não confundir com o span acima.
        _section_label("Mapa de Diferença (ΔT)")
        st.session_state.setdefault("assimetria_diff_delta", 2.0)
        # Par coeso: campo Δ máx + botão Auto lado a lado (mesma largura), alinhados pela base para o
        # botão encostar na caixa do campo; coluna final é só respiro. Container keyed → CSS escopado.
        with st.container(key="rtactl_diff_assimetria"):
            dcol, acol, _sp = st.columns([2, 2, 6], vertical_alignment="bottom")
            # botão tratado ANTES do number_input p/ setar o session_state sem erro de widget já criado
            if acol.button("Auto", key="assimetria_diff_auto", use_container_width=True,
                           help="Define Δ como o máximo |ΔT| encontrado entre as duas imagens"):
                st.session_state["assimetria_diff_delta"] = max(0.1, round(float(np.abs(diff).max()), 1))
                st.rerun()
            diff_delta = dcol.number_input("Δ máx (± °C)", min_value=0.1, step=0.5, format="%.1f",
                                           key="assimetria_diff_delta")
        st.caption("Diferença (1−2), simétrica em torno de zero: azul = 1 mais fria · branco ≈ 0 · "
                   "vermelho = 1 mais quente.")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader(label1)
            fig1 = heatmap(m1, colorscale, span_min, span_max, grid=grade)  # mesma paleta+span da col2
            fig1.update_layout(height=_COMPARE_HEIGHT)
            st.plotly_chart(fig1, use_container_width=True)
        with col2:
            st.subheader(label2)
            fig2 = heatmap(m2, colorscale, span_min, span_max, grid=grade)
            fig2.update_layout(height=_COMPARE_HEIGHT)
            st.plotly_chart(fig2, use_container_width=True)
        with col3:
            st.subheader("Diferença (1 − 2)")
            fig3 = heatmap(diff, "RdBu_r", -diff_delta, diff_delta)  # divergente, simétrico em zero
            fig3.update_layout(height=_COMPARE_HEIGHT)
            st.plotly_chart(fig3, use_container_width=True)

        max_abs = float(np.abs(diff).max())
        st.metric("Diferença Máxima Absoluta", f"{max_abs:.2f} °C")
        st.caption("Maior variação de temperatura encontrada entre as duas imagens (sem considerar direção)")
        delta_min, delta_avg, delta_max = float(diff.min()), float(diff.mean()), float(diff.max())
        d1, d2, d3 = st.columns(3)
        d1.metric("ΔT Mínimo", f"{delta_min:.2f} °C", delta=f"{delta_min:.2f} °C")
        d2.metric("ΔT Médio", f"{delta_avg:.2f} °C", delta=f"{delta_avg:.2f} °C")
        d3.metric("ΔT Máximo", f"{delta_max:.2f} °C", delta=f"{delta_max:.2f} °C")
        if max_abs >= 0.5:
            st.error(
                f"Assimetria relevante detectada: ΔT de {max_abs:.2f}°C "
                "(referência clínica: ΔT ≥ 0,5°C indica assimetria relevante, "
                "conforme literatura de meta-análise)"
            )
        else:
            st.success("Sem assimetria clinicamente relevante (ΔT < 0,5°C)")
        st.download_button(
            "Exportar Laudo PDF",
            data=build_assimetria_pdf(
                m1, m2, diff, max_abs, delta_min, delta_avg, delta_max,
                max_abs >= 0.5, colorscale, span_min, span_max, diff_delta,
                label1, label2,
                st.session_state.get("patient_name", ""),
                st.session_state.get("session_date", ""),
                st.session_state.get("report_cfg"),
            ),
            file_name="laudo_assimetria.pdf",
            mime="application/pdf",
            key="assimetria_pdf",
        )
        return

    # ---- modo Evolução Temporal (Antes x Depois) ----
    st.markdown(_MODEBAR_CENTER_CSS, unsafe_allow_html=True)  # centraliza a modebar sobre cada mapa
    h, w = m1.shape
    roi_type_evo = st.radio("Tipo de ROI", ROI_TYPES, horizontal=True, key="roi_evo")
    st.info(_ROI_MODEBAR_HINT[roi_type_evo])
    st.caption(
        "Desenhe a ROI na imagem Antes: ela é replicada automaticamente no Depois. "
        "Você também pode desenhar diretamente no Depois para comparar uma região diferente."
    )
    dragmode = "lasso" if roi_type_evo == "Forma Livre" else "select"

    # nonce por imagem: incrementá-lo troca a `key` do plotly_chart, recriando o componente sem
    # seleção — é assim que "Resetar ROI" limpa só aquela imagem (sem recarregar a página).
    st.session_state.setdefault("evo_nonce_antes", 0)
    st.session_state.setdefault("evo_nonce_depois", 0)

    col1, col2 = st.columns(2)  # duas colunas alinhadas (Antes/Depois); sem figura de diferença
    with col1:
        st.subheader(label1)
        fig1 = heatmap(m1, colorscale, span_min, span_max, grid=grade)  # mesma paleta+span da col2
        fig1.update_layout(height=_COMPARE_HEIGHT, dragmode=dragmode)
        _enable_select_buttons(fig1)  # sem isto, o Plotly esconde Box/Lasso Select em heatmap
        # key inclui roi_type (troca de ícone da modebar) e nonce (Resetar ROI)
        key1 = f"thermal_select_evo_antes_{roi_type_evo}_{st.session_state['evo_nonce_antes']}"
        sel1 = st.plotly_chart(
            fig1, use_container_width=True, on_select="rerun", key=key1, config=_SELECT_CONFIG,
        )
        mask1 = _mask_from_selection(sel1, roi_type_evo, w, h)
        _roi_stats_caption(m1, mask1, "ROI Antes")
        rc1, _ = st.columns(2)  # estreita o botão a ~50% da coluna, sem mexer na imagem acima
        if rc1.button("Resetar ROI", key="reset_antes", use_container_width=True):
            st.session_state["evo_nonce_antes"] += 1
            st.rerun()

    with col2:
        st.subheader(label2)
        fig2 = heatmap(m2, colorscale, span_min, span_max, grid=grade)  # mesma paleta+span da col1
        fig2.update_layout(height=_COMPARE_HEIGHT, dragmode=dragmode)
        key2 = f"thermal_select_evo_depois_{roi_type_evo}_{st.session_state['evo_nonce_depois']}"
        # decide o espelhamento pela seleção persistida do Depois (run anterior) antes de renderizar
        prev2 = st.session_state.get(key2)
        espelhando = _mask_from_selection(prev2, roi_type_evo, w, h) is None
        if espelhando:  # sobrepõe o contorno da ROI do Antes enquanto não há desenho próprio no Depois
            for shp in _roi_outline(sel1, roi_type_evo, w, h):
                fig2.add_shape(**shp)
        _enable_select_buttons(fig2)
        sel2 = st.plotly_chart(
            fig2, use_container_width=True, on_select="rerun", key=key2, config=_SELECT_CONFIG,
        )
        mask2_own = _mask_from_selection(sel2, roi_type_evo, w, h)
        mask2 = mask2_own if mask2_own is not None else mask1  # espelhamento padrão do Antes
        _roi_stats_caption(m2, mask2, "ROI Depois")
        if mask2_own is None and mask1 is not None:
            st.caption("Contorno azul = mesma ROI do Antes, replicada aqui.")
        rc2, _ = st.columns(2)  # estreita o botão a ~50% da coluna, sem mexer na imagem acima
        if rc2.button("Resetar ROI", key="reset_depois", use_container_width=True):
            st.session_state["evo_nonce_depois"] += 1
            st.rerun()

    # ---- Métricas de ΔT restritas à ÁREA da ROI (interseção Antes ∩ Depois) ----
    # Quando o Depois espelha o Antes, mask2 == mask1 → interseção = a própria ROI (Antes como
    # referência de área). Quando o usuário desenha regiões diferentes, usa a sobreposição das duas.
    area_mask = (mask1 & mask2) if (mask1 is not None and mask2 is not None) else None
    st.subheader("Variação térmica na ROI (ΔT em magnitude)")
    if area_mask is None:
        st.info("Selecione uma ROI na imagem Antes (e, se desejar, uma diferente no Depois) "
                "para calcular as métricas de ΔT restritas à região.")
    elif int(area_mask.sum()) == 0:
        st.warning("As ROIs de Antes e Depois não se sobrepõem. Redesenhe regiões com interseção "
                   "ou use \"Resetar ROI\" no Depois para voltar a espelhar o Antes.")
    else:
        region = np.abs(diff[area_mask])  # ΔT em magnitude apenas dentro da ROI
        rm1, rm2 = float(m1[area_mask].mean()), float(m2[area_mask].mean())
        delta = rm2 - rm1  # ΔT médio COM sinal (direção); sem valor absoluto
        pct = (delta / rm1 * 100) if rm1 else 0.0
        e1, e2, e3, e4 = st.columns(4)
        dmin = float(region.min())
        # 0.00°C costuma ser só pixel de borda sem significado clínico → mostra "—" em vez do número
        e1.metric("ΔT Mínimo", "—" if round(dmin, 2) == 0.0 else f"{dmin:.2f} °C")
        e2.metric("ΔT Médio", f"{float(region.mean()):.2f} °C")
        e3.metric("ΔT Máximo", f"{float(region.max()):.2f} °C")
        # 4º card: predominância (direção) — ΔT médio COM sinal + % como delta colorido.
        # delta_color="inverse": redução (negativo) em verde e aumento (positivo) em vermelho,
        # coerente com a faixa abaixo (success=redução / warning=aumento). "off" quando estável.
        estavel = abs(delta) < 0.1
        e4.metric("Predominância", f"{delta:+.2f} °C",
                  delta=(None if estavel else f"{pct:+.1f}%"),
                  delta_color=("off" if estavel else "inverse"))
        if estavel:
            st.info(f"Predominância na ROI: temperatura média **estável** — {rm1:.2f}°C → {rm2:.2f}°C ({pct:+.1f}%)")
        elif delta > 0:
            st.warning(f"Predominância na ROI: **aumento** de temperatura — {rm1:.2f}°C → {rm2:.2f}°C (+{delta:.2f}°C, {pct:+.1f}%)")
        else:
            st.success(f"Predominância na ROI: **redução** de temperatura — {rm1:.2f}°C → {rm2:.2f}°C ({delta:.2f}°C, {pct:+.1f}%)")

    # ---- Registro de pontos nomeados + Laudo PDF do paciente ----
    st.markdown("---")
    st.subheader("Pontos de interesse — evolução")
    st.session_state.setdefault("points_evo", [])
    nome = st.text_input("Nome do ponto", placeholder="ex: Lombar, Trapézio", key="evo_nome")
    if st.button("Salvar ponto", key="evo_save"):
        sa, sd = mask_stats(m1, mask1), mask_stats(m2, mask2)  # ROI atual de cada imagem
        if sa is None or sd is None:
            st.error("Desenhe uma ROI em Antes e em Depois antes de salvar o ponto.")
        else:
            antes, depois = sa["Méd°C"], sd["Méd°C"]
            dt = round(depois - antes, 2)
            var = round((dt / antes * 100) if antes else 0.0, 1)
            st.session_state["points_evo"].append({
                "Nome": nome or f"Ponto {len(st.session_state['points_evo']) + 1}",
                "Tipo": roi_type_evo,
                "Temp. Antes °C": antes, "Temp. Depois °C": depois,
                "ΔT °C": dt, "Variação %": var,
                "Variância Antes": sa["Variância"], "Variância Depois": sd["Variância"],
            })

    if st.session_state["points_evo"]:
        df = pd.DataFrame(st.session_state["points_evo"])
        cols_show = ["Nome", "Temp. Antes °C", "Temp. Depois °C", "ΔT °C", "Variação %"]
        st.dataframe(df[cols_show], use_container_width=True)
        paciente = st.session_state.get("patient_name", "")
        data_sessao = st.session_state.get("session_date", "")
        cclear, ccsv = st.columns(2)
        if cclear.button("Limpar pontos", key="evo_clear"):
            st.session_state["points_evo"] = []
            st.rerun()
        ccsv.download_button(
            "Baixar CSV", df.to_csv(index=False).encode("utf-8"),
            "pontos_evolucao.csv", "text/csv", key="evo_csv",
        )
        st.download_button(
            "Exportar Laudo PDF",
            # E1: colormap do PDF inalterado — default fixo "Padrão Clínico" (removido o dropdown antigo
            # da UI). Migração do PDF para os Padrões de Análise fica para um passo futuro separado.
            build_laudo_pdf(m1, m2, st.session_state["points_evo"], paciente, "Padrão Clínico",
                            data_sessao, st.session_state.get("report_cfg")),
            "laudo_evolucao.pdf", "application/pdf", key="evo_pdf",
        )
    else:
        st.caption("Nenhum ponto salvo ainda.")


modo = st.radio(
    "Modo de análise",
    ["Imagem Única", "Assimetria Contralateral (D x E)", "Evolução Temporal (Antes x Depois)"],
    horizontal=True,
)

# Configuração do relatório (barra lateral) — compartilhada entre os modos, usada no rodapé dos PDFs.
st.session_state["report_cfg"] = report_config()
# Configuração de Imagens (barra lateral) — visibilidade dos Padrões de Análise no seletor (global).
image_config()
# [OFFLINE] gestão de acesso removida (my_account, users_config — requer auth).
# my_account()
# if st.session_state.get("role") == "Administrador":
#     users_config()

# Dados do paciente compartilhados entre os três modos (aparecem automaticamente nos PDFs).
pcol, dcol = st.columns(2)
pcol.text_input("Nome do Paciente", key="patient_name", placeholder="opcional")
dcol.text_input("Data da Sessão", key="session_date", placeholder="dd/mm/aaaa (opcional)")

if modo == "Imagem Única":
    single_mode()
elif modo.startswith("Assimetria"):
    comparison_mode("assimetria", "Lado Direito", "Lado Esquerdo")
else:
    comparison_mode("evolucao", "Antes", "Depois")
