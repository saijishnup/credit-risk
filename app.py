"""Credit Risk Predictor — standalone demo.

Loads pre-trained artifacts from `models/` (produced by Section 7b of the
training notebook) and serves the Gradio UI. Does NOT retrain anything —
safe to deploy on Hugging Face Spaces or run locally without Kaggle.

Run:
    python app.py

Env vars:
    MODELS_DIR   directory containing the .joblib artifacts (default: "models")
    SHARE        "true" to also open a public gradio.live tunnel (default: "false")
    GITHUB_URL   target of the "View on GitHub" button
"""
import io
import os
import re
import sys

import gradio as gr
from gradio.themes import Base, GoogleFont
import joblib
import matplotlib
import numpy as np
from matplotlib.figure import Figure  # no pyplot: figures are GC'd, no global state

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # repo root, for `src`
from src.preprocessing import calibrate, engineer_features

MODELS_DIR = os.environ.get('MODELS_DIR', 'models')

# Edit this to point the GitHub button at your own repo.
GITHUB_URL = os.environ.get('GITHUB_URL', 'https://github.com/saijishnup/Credit-Risk-Predictor')


def load_artifacts():
    """model_aucs.joblib is {model name: AUC}; each model lives at
    <name lowercased, spaces -> _>.joblib (same rule as the notebook)."""
    aucs = joblib.load(os.path.join(MODELS_DIR, 'model_aucs.joblib'))
    models = {n: joblib.load(os.path.join(MODELS_DIR, n.replace(' ', '_').lower() + '.joblib'))
              for n in aucs}
    return aucs, models


MODEL_AUCS, models = load_artifacts()

# Gauge / bar-chart scale. Calibrated probabilities are mostly < 50%
# (real default rate is ~6.7%), so a 0-100% axis would hide everything.
GAUGE_MAX = 0.5


# ══════════════════════════════════════════════════════════════════════════
#  Design tokens — muted amber-on-graphite (dark) / warm paper (light).
#  Each token = (dark, light). Everything downstream uses CSS variables,
#  so the whole UI (incl. charts) follows Gradio's light/dark switch.
# ══════════════════════════════════════════════════════════════════════════
TOKENS = {
    #  name       dark       light
    'bg':       ('#0A0C10', '#F4F5F7'),
    'panel':    ('#12151B', '#FFFFFF'),
    'panel-alt': ('#171B22', '#EEF0F4'),
    'border':   ('#252A33', '#D3D8E0'),
    'text':     ('#E5E8EC', '#14181F'),
    'muted':    ('#8891A0', '#586172'),
    'faint':    ('#5C6473', '#7B8494'),
    'accent':   ('#D9A62B', '#B37F08'),   # amber — primary actions, key figures
    'success':  ('#3FA96B', '#2C8A57'),   # low risk
    'danger':   ('#C1443B', '#B3362E'),   # high risk
}
DARK = {k: v[0] for k, v in TOKENS.items()}  # hex placeholders for matplotlib


def V(name: str) -> str:
    """CSS variable reference for a token."""
    return f'var(--crp-{name})'


FONT_SANS = "'Tomorrow', 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'SF Mono', Consolas, monospace"


# ── Hand-drawn line icons (stroke, currentColor) — no external icon font ────
def icon(name: str, size: int = 16) -> str:
    paths = {
        'user': '<circle cx="10" cy="7" r="3.2"/><path d="M3.5 17c1-3.4 4-5 6.5-5s5.5 1.6 6.5 5"/>',
        'clock': '<circle cx="10" cy="10" r="7.2"/><path d="M10 5.8V10l3 2"/>',
        'bank': '<path d="M3 8.2 10 3l7 5.2"/><path d="M4 8.2h12V16H4z"/><path d="M4 16h12"/><path d="M7 8.2V16M10 8.2V16M13 8.2V16"/>',
        'sliders': '<path d="M3 6h9M15 6h2M3 14h2M8 14h9"/><circle cx="12" cy="6" r="1.8"/><circle cx="5" cy="14" r="1.8"/>',
        'chart': '<path d="M3 17V3"/><path d="M3 17h14"/><rect x="5.5" y="10" width="2.2" height="7"/><rect x="9.4" y="6.5" width="2.2" height="10.5"/><rect x="13.3" y="12.5" width="2.2" height="4.5"/>',
        'info': '<circle cx="10" cy="10" r="7.2"/><path d="M10 9v4.4"/><circle cx="10" cy="6.6" r="0.15" fill="currentColor" stroke-width="1.8"/>',
        'github': '<path d="M10 2.2c-4.3 0-7.8 3.5-7.8 7.8 0 3.5 2.2 6.4 5.4 7.4.4.1.5-.2.5-.4v-1.4c-2.2.5-2.7-1-2.7-1-.4-.9-.9-1.2-.9-1.2-.7-.5.1-.5.1-.5.8.1 1.2.8 1.2.8.7 1.3 1.9.9 2.3.7.1-.5.3-.9.5-1.1-1.8-.2-3.6-.9-3.6-3.9 0-.9.3-1.6.8-2.1-.1-.2-.4-1 .1-2.1 0 0 .7-.2 2.2.8.6-.2 1.3-.3 2-.3.7 0 1.4.1 2 .3 1.5-1 2.2-.8 2.2-.8.4 1.1.2 1.9.1 2.1.5.6.8 1.3.8 2.1 0 3-1.8 3.7-3.6 3.9.3.3.5.8.5 1.6v2.3c0 .2.1.5.6.4 3.1-1.1 5.4-4 5.4-7.4 0-4.3-3.5-7.8-7.9-7.8z" fill="currentColor" stroke="none"/>',
        'search': '<circle cx="8.6" cy="8.6" r="5.4"/><path d="M16.5 16.5l-3.8-3.8"/>',
        'refresh': '<path d="M4 10a6 6 0 0 1 10.2-4.2M16 10a6 6 0 0 1-10.2 4.2"/><path d="M14.6 3.2v3h-3M5.4 16.8v-3h3"/>',
    }
    body = paths.get(name, '')
    fill = 'none' if name != 'github' else 'currentColor'
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 20 20" fill="{fill}" '
            f'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" '
            f'stroke-linejoin="round" style="flex:none">{body}</svg>')


def section_label(name: str, text: str) -> str:
    return (f'<div class="crp-section-label">{icon(name, 15)}'
            f'<span>{text}</span></div>')


# ── Matplotlib figure -> theme-aware inline SVG ───────────────────────────────
def fig_to_html(fig, salt: str) -> str:
    """Render fig as transparent SVG, then swap the (dark) placeholder hex
    colours for CSS variables so the chart restyles with the page theme."""
    buf = io.StringIO()
    with matplotlib.rc_context({'svg.hashsalt': salt}):
        fig.savefig(buf, format='svg', transparent=True)
    svg = buf.getvalue()
    svg = svg[svg.index('<svg'):]                                   # drop xml/doctype header
    svg = re.sub(r'(<svg[^>]*?) width="[^"]*" height="[^"]*"',      # make responsive
                 r'\1 width="100%"', svg, count=1)
    for name, hex_ in DARK.items():
        svg = re.sub(re.escape(hex_), V(name), svg, flags=re.IGNORECASE)
    return f'<div class="crp-chart">{svg}</div>'


# ── Risk gauge chart ──────────────────────────────────────────────────────────
def make_gauge(prob, threshold):
    fig = Figure(figsize=(4.6, 2.7))
    ax = fig.add_subplot(111, aspect='equal')
    frac = min(prob / GAUGE_MAX, 1.0)  # needle position; text below shows the true value

    theta = np.linspace(np.pi, 0, 300)
    ax.plot(np.cos(theta), np.sin(theta), color=DARK['border'], linewidth=14, solid_capstyle='round')

    fill_theta = np.linspace(np.pi, np.pi - np.pi * frac, 300)
    color = DARK['danger'] if prob >= threshold else DARK['success']
    ax.plot(np.cos(fill_theta), np.sin(fill_theta), color=color, linewidth=14, solid_capstyle='round')

    angle = np.pi - np.pi * frac
    ax.annotate('', xy=(0.7 * np.cos(angle), 0.7 * np.sin(angle)), xytext=(0, 0),
                arrowprops=dict(arrowstyle='-|>', color=DARK['text'], lw=1.6, mutation_scale=13))
    ax.plot(0, 0, 'o', color=DARK['text'], markersize=5, zorder=5)

    ax.text(-1.05, -0.16, '0', color=DARK['muted'], fontsize=8.5, ha='center', family='monospace')
    ax.text(1.05, -0.16, f'{GAUGE_MAX*100:.0f}%+', color=DARK['muted'], fontsize=8.5, ha='center', family='monospace')
    ax.text(0, -0.32, f'{prob*100:.1f}%', color=color, fontsize=20, fontweight='bold',
            ha='center', family='monospace')
    ax.text(0, -0.54, 'Default probability', color=DARK['muted'], fontsize=8.5, ha='center')

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.7, 1.05)
    ax.axis('off')
    fig.tight_layout(pad=0.2)
    return fig_to_html(fig, 'gauge')


# ── Per-model bar chart ───────────────────────────────────────────────────────
def make_bar(probs_individual, ensemble_prob, threshold):
    items  = list(probs_individual.items()) + [('Ensemble', ensemble_prob)]
    names  = [k for k, _ in items]
    vals   = [v for _, v in items]
    colors = [DARK['danger'] if v >= threshold else DARK['success'] for v in vals]
    edges  = [DARK['accent'] if n == 'Ensemble' else 'none' for n in names]
    lw     = [1.6 if n == 'Ensemble' else 0 for n in names]

    fig = Figure(figsize=(5.6, 3.1))
    ax = fig.add_subplot(111)
    ax.set_facecolor('none')
    xmax = max(GAUGE_MAX, max(vals) * 1.15)

    bars = ax.barh(names, vals, color=colors, edgecolor=edges, linewidth=lw, height=0.58)
    ax.axvline(threshold, color=DARK['accent'], linestyle='--', linewidth=1.2,
               label=f'Threshold ({threshold:.2f})')
    ax.set_xlim(0, xmax)
    ax.set_xlabel('Default probability', color=DARK['muted'], fontsize=9)
    ax.tick_params(colors=DARK['muted'], labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(DARK['border'])
    for bar, val in zip(bars, vals):
        ax.text(min(val + 0.02 * xmax, 0.88 * xmax), bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', color=DARK['text'], fontsize=8, family='monospace')
    ax.legend(facecolor=DARK['panel'], edgecolor=DARK['border'], labelcolor=DARK['muted'],
              fontsize=8.5, framealpha=1)
    fig.tight_layout(pad=0.6)
    return fig_to_html(fig, 'bar')


# ── Core prediction function ──────────────────────────────────────────────────
def predict(util, age, late3059, debt, income, opencredit,
            late90, realestate, late6089, dependents, threshold):

    args = (util, age, late3059, debt, income, opencredit,
            late90, realestate, late6089, dependents, threshold)
    if any(v is None for v in args):  # a cleared slider number box sends None
        raise gr.Error('Please fill in every field.')

    X = engineer_features(*args[:-1])

    # Models were trained on SMOTE-balanced data -> map back to the real ~6.7% prior.
    probs_individual = {
        name: float(calibrate(pipe.predict_proba(X)[0, 1]))
        for name, pipe in models.items()
    }

    weights = np.array([MODEL_AUCS[n] for n in models])
    weights /= weights.sum()
    ensemble_prob = float(sum(probs_individual[n] * weights[i]
                               for i, n in enumerate(models)))

    verdict = ensemble_prob >= threshold
    if ensemble_prob >= 2 * threshold:
        tier, tier_color = 'High risk', V('danger')
    elif ensemble_prob >= threshold:
        tier, tier_color = 'Medium risk', V('accent')
    else:
        tier, tier_color = 'Low risk', V('success')

    decision = 'Default likely' if verdict else 'No default expected'

    html = f"""
    <div class="crp-result">
      <div class="crp-badge" style="--tier-color:{tier_color}">{tier}</div>
      <div class="crp-headline">{ensemble_prob*100:.1f}<span>%</span></div>
      <div class="crp-sub">Ensemble default probability</div>
      <div class="crp-metrics">
        <div class="crp-metric"><span>Threshold</span><b>{threshold*100:.0f}%</b></div>
        <div class="crp-metric"><span>Decision</span><b style="color:{tier_color}">{decision}</b></div>
        <div class="crp-metric"><span>Models</span><b>{len(models)}</b></div>
      </div>
    </div>
    """

    gauge = make_gauge(ensemble_prob, threshold)
    bar   = make_bar(probs_individual, ensemble_prob, threshold)
    return html, gauge, bar


EMPTY_STATE = f"""
<div class="crp-empty">
  {icon('chart', 26)}
  <p>Adjust the borrower profile and click <b>Predict risk</b></p>
</div>
"""

ABOUT_HTML = f"""
<div class="crp-about">
  <p>Predicts the probability that a borrower will default within two years,
  trained on Kaggle's <i>Give Me Some Credit</i> dataset (~150k records,
  10 financial features). Model outputs are rebalanced to the real ~6.7%
  default rate, so probabilities are on a realistic scale.</p>
  <p><b>Models:</b> Logistic Regression, Extra Trees, Random Forest, XGBoost,
  LightGBM, and a Neural Network — combined into an AUC-weighted ensemble.</p>
  <p><b>Metric:</b> ROC-AUC on a held-out stratified test split, with SMOTE
  applied to the training set only.</p>
  <p class="crp-disclaimer">Educational project — not a substitute for a
  regulated credit decision system.</p>
</div>
"""


def _vars(idx: int) -> str:
    return '\n'.join(f'    --crp-{k}: {v[idx]};' for k, v in TOKENS.items())


CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Tomorrow:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {{
{_vars(1)}
}}
.dark {{
{_vars(0)}
}}

.gradio-container {{
    background: {V('bg')} !important;
    font-family: {FONT_SANS} !important;
}}
.crp-shell {{
    max-width: 1180px !important;
    margin: 0 auto !important;
    width: 100% !important;
}}
* {{ font-family: {FONT_SANS}; }}

.crp-header {{
    display:flex; align-items:center; justify-content:space-between;
    padding: 6px 4px 18px; border-bottom: 1px solid {V('border')}; margin-bottom: 18px;
}}
.crp-header-left {{ display:flex; align-items:center; gap:12px; }}
.crp-mark {{
    width:34px; height:34px; border:1.5px solid {V('accent')}; border-radius:4px;
    display:flex; align-items:center; justify-content:center; color:{V('accent')};
    font-family:{FONT_MONO}; font-weight:600; font-size:15px;
}}
.crp-title {{ color:{V('text')}; font-size:1.15rem; font-weight:600; margin:0; letter-spacing:-0.01em; }}
.crp-subtitle {{ color:{V('muted')}; font-size:0.8rem; margin:2px 0 0; }}
.crp-github {{
    display:flex; align-items:center; gap:7px; color:{V('muted')} !important;
    border:1px solid {V('border')}; border-radius:4px; padding:7px 12px;
    font-size:0.82rem; text-decoration:none !important; transition:border-color .15s, color .15s;
}}
.crp-github:hover {{ border-color:{V('accent')}; color:{V('text')} !important; }}

.crp-section-label {{
    display:flex; align-items:center; gap:7px; color:{V('accent')};
    font-size:0.82rem; font-weight:600; margin: 2px 0 10px;
}}

.crp-result {{ padding: 4px 2px 14px; }}
.crp-badge {{
    display:inline-block; font-size:0.72rem; font-weight:600; letter-spacing:.02em;
    color: var(--tier-color); border:1px solid var(--tier-color); border-radius:3px;
    padding: 3px 9px; margin-bottom: 12px;
}}
.crp-headline {{
    font-family:{FONT_MONO}; font-size:2.6rem; font-weight:600; color:{V('text')}; line-height:1;
}}
.crp-headline span {{ font-size:1.4rem; color:{V('muted')}; }}
.crp-sub {{ color:{V('muted')}; font-size:0.82rem; margin: 4px 0 16px; }}
.crp-metrics {{ display:flex; gap:22px; border-top:1px solid {V('border')}; padding-top:12px; }}
.crp-metric {{ display:flex; flex-direction:column; gap:3px; }}
.crp-metric span {{ color:{V('muted')}; font-size:0.72rem; }}
.crp-metric b {{ font-family:{FONT_MONO}; color:{V('text')}; font-size:0.92rem; }}

.crp-empty {{
    display:flex; flex-direction:column; align-items:center; justify-content:center;
    gap:12px; color:{V('muted')}; padding: 48px 12px; border:1px dashed {V('border')}; border-radius:4px;
}}
.crp-empty p {{ font-size:0.85rem; margin:0; text-align:center; }}

.crp-chart {{
    background:{V('panel')}; border:1px solid {V('border')}; border-radius:4px;
    padding:8px; margin-top:10px;
}}
.crp-chart svg {{ width:100%; height:auto; display:block; }}

.crp-about p {{ color:{V('muted')}; font-size:0.83rem; line-height:1.55; margin:0 0 10px; }}
.crp-about b {{ color:{V('text')}; }}
.crp-disclaimer {{ color:{V('faint')} !important; font-style:italic; font-size:0.76rem !important; }}

.crp-footer {{ text-align:center; color:{V('faint')}; font-size:0.74rem; padding: 20px 0 6px; }}

/* sharp corners, hairline borders on gradio's own groups */
.gr-group, .block {{ border-radius: 4px !important; }}
"""


# Light values are the plain keys, dark values the `_dark` keys — Gradio then
# switches automatically with the system / ?__theme= / Settings toggle.
L = {k: v[1] for k, v in TOKENS.items()}
D = DARK

THEME = Base(
    primary_hue='amber',
    neutral_hue='slate',
    font=[GoogleFont('Tomorrow'), 'sans-serif'],
    font_mono=[GoogleFont('JetBrains Mono'), 'monospace'],
).set(
    body_background_fill=L['bg'],               body_background_fill_dark=D['bg'],
    body_text_color=L['text'],                  body_text_color_dark=D['text'],
    block_background_fill=L['panel'],           block_background_fill_dark=D['panel'],
    block_border_color=L['border'],             block_border_color_dark=D['border'],
    block_label_text_color=L['muted'],          block_label_text_color_dark=D['muted'],
    block_title_text_color=L['muted'],          block_title_text_color_dark=D['muted'],
    input_background_fill=L['panel-alt'],       input_background_fill_dark=D['panel-alt'],
    input_border_color=L['border'],             input_border_color_dark=D['border'],
    button_primary_background_fill=L['accent'], button_primary_background_fill_dark=D['accent'],
    button_primary_background_fill_hover='#9A6C06',
    button_primary_background_fill_hover_dark='#C29426',
    button_primary_text_color='#FFFFFF',        button_primary_text_color_dark=D['bg'],
    button_secondary_background_fill='transparent',
    button_secondary_background_fill_dark='transparent',
    button_secondary_border_color=L['border'],  button_secondary_border_color_dark=D['border'],
    button_secondary_text_color=L['muted'],     button_secondary_text_color_dark=D['muted'],
    slider_color=L['accent'],                   slider_color_dark=D['accent'],
)

with gr.Blocks(title='Credit Risk Prediction using ML') as demo:
  with gr.Column(elem_classes=['crp-shell']):

    gr.HTML(f"""
    <div class="crp-header">
      <div class="crp-header-left">
        <div class="crp-mark">CR</div>
        <div>
          <p class="crp-title">Credit Risk Prediction</p>
          <p class="crp-subtitle">Supervised ML &nbsp;·&nbsp; Ensemble &nbsp;·&nbsp; Binary classification</p>
        </div>
      </div>
      <a class="crp-github" href="{GITHUB_URL}" target="_blank" rel="noopener">
        {icon('github', 16)}<span>View on GitHub</span>
      </a>
    </div>
    """)

    with gr.Accordion("About this project", open=False):
        gr.HTML(ABOUT_HTML)

    with gr.Row(equal_height=False):

        with gr.Column(scale=1, min_width=320):
            with gr.Group():
                gr.HTML(section_label('user', 'Borrower profile'))
                util       = gr.Slider(0.0, 1.5,   value=0.3,  step=0.01, label='Revolving utilization (0–1.5)')
                age        = gr.Slider(18,  100,    value=45,   step=1,    label='Age')
                income     = gr.Slider(0,   50000,  value=5000, step=100,  label='Monthly income ($)')
                debt       = gr.Slider(0.0, 5.0,    value=0.3,  step=0.01, label='Debt ratio')
                dependents = gr.Slider(0,   10,     value=1,    step=1,    label='Number of dependents')

            with gr.Group():
                gr.HTML(section_label('clock', 'Payment history'))
                late3059 = gr.Slider(0, 20, value=0, step=1, label='Times 30–59 days late')
                late6089 = gr.Slider(0, 20, value=0, step=1, label='Times 60–89 days late')
                late90   = gr.Slider(0, 20, value=0, step=1, label='Times 90+ days late')

            with gr.Group():
                gr.HTML(section_label('bank', 'Credit lines'))
                opencredit = gr.Slider(0, 30, value=5, step=1, label='Open credit lines')
                realestate = gr.Slider(0, 30, value=1, step=1, label='Real estate loans')

            with gr.Group():
                gr.HTML(section_label('sliders', 'Settings'))
                threshold = gr.Slider(0.02, 0.5, value=0.10, step=0.01, label='Decision threshold (default probability)')

            with gr.Row():
                btn_predict = gr.Button('Predict risk', variant='primary',   scale=3)
                btn_reset   = gr.Button('Reset',         variant='secondary', scale=1)

        with gr.Column(scale=1, min_width=340):
            gr.HTML(section_label('chart', 'Prediction result'))
            result_html = gr.HTML(EMPTY_STATE)
            gauge_plot  = gr.HTML()
            bar_plot    = gr.HTML()

    all_inputs  = [util, age, late3059, debt, income, opencredit,
                   late90, realestate, late6089, dependents, threshold]
    all_outputs = [result_html, gauge_plot, bar_plot]

    btn_predict.click(fn=predict, inputs=all_inputs, outputs=all_outputs)

    btn_reset.click(
        fn=lambda: [0.3, 45, 0, 0.3, 5000, 5, 0, 1, 0, 1, 0.10],
        inputs=[],
        outputs=all_inputs
    )

    gr.HTML(f"""
    <div class="crp-footer">
      Models: Logistic Regression · Extra Trees · Random Forest · XGBoost · LightGBM · Neural Network
    </div>
    """)


if __name__ == '__main__':
    share = os.environ.get('SHARE', 'false').lower() == 'true'
    demo.launch(share=share, pwa=True, theme=THEME, css=CSS)