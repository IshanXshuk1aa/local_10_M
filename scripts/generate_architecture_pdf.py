"""
PS-10M Technical Architecture Documentation & PDF Generator
Generates a complete, publication-grade HTML document with embedded vector (SVG) diagrams
and compiles it into a high-resolution PDF using headless Microsoft Edge or Google Chrome.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
HTML_OUTPUT_PATH = DOCS_DIR / "PS10M_Technical_Architecture.html"
PDF_OUTPUT_PATH = PROJECT_ROOT / "PS10M_Technical_Architecture.pdf"

# -----------------------------------------------------------------------------
# SVG Diagram Definitions
# -----------------------------------------------------------------------------

SYSTEM_ARCHITECTURE_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 480" width="100%" class="diagram-svg">
  <defs>
    <linearGradient id="grad-blue" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#1e3a8a"/>
      <stop offset="100%" stop-color="#3b82f6"/>
    </linearGradient>
    <linearGradient id="grad-green" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#065f46"/>
      <stop offset="100%" stop-color="#10b981"/>
    </linearGradient>
    <linearGradient id="grad-purple" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#4c1d95"/>
      <stop offset="100%" stop-color="#8b5cf6"/>
    </linearGradient>
    <linearGradient id="grad-amber" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#78350f"/>
      <stop offset="100%" stop-color="#f59e0b"/>
    </linearGradient>
    <filter id="shadow" x="-5%" y="-5%" width="110%" height="115%">
      <feDropShadow dx="2" dy="3" stdDeviation="3" flood-opacity="0.15"/>
    </filter>
  </defs>

  <!-- Background Canvas -->
  <rect width="920" height="480" fill="#f8fafc" rx="8" stroke="#e2e8f0"/>

  <!-- User Interaction Layer -->
  <rect x="30" y="25" width="860" height="65" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" rx="6" filter="url(#shadow)"/>
  <text x="45" y="45" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#64748b">USER INTERACTION LAYER</text>
  <rect x="220" y="38" width="220" height="40" fill="url(#grad-blue)" rx="4"/>
  <text x="330" y="63" font-family="monospace" font-size="12" font-weight="600" fill="#ffffff" text-anchor="middle">scripts/training/train.py</text>
  <rect x="480" y="38" width="220" height="40" fill="url(#grad-blue)" rx="4"/>
  <text x="590" y="63" font-family="monospace" font-size="12" font-weight="600" fill="#ffffff" text-anchor="middle">scripts/inference/chat.py</text>

  <!-- Connectors -->
  <path d="M 330 78 L 330 115" stroke="#94a3b8" stroke-width="2" stroke-dasharray="4"/>
  <path d="M 590 78 L 590 115" stroke="#94a3b8" stroke-width="2" stroke-dasharray="4"/>

  <!-- Configuration Layer -->
  <rect x="30" y="115" width="860" height="55" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" rx="6" filter="url(#shadow)"/>
  <text x="45" y="135" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#64748b">CONFIGURATION SUBSYSTEM</text>
  <rect x="250" y="125" width="420" height="35" fill="#f1f5f9" stroke="#94a3b8" rx="4"/>
  <text x="460" y="147" font-family="monospace" font-size="12" font-weight="600" fill="#1e293b" text-anchor="middle">configs/model/ps10m.yaml  &rarr;  ps10m.config.ModelConfig (Pydantic)</text>

  <!-- Connectors to 3 Pillars -->
  <path d="M 180 170 L 180 200" stroke="#94a3b8" stroke-width="2"/>
  <path d="M 460 170 L 460 200" stroke="#94a3b8" stroke-width="2"/>
  <path d="M 740 170 L 740 200" stroke="#94a3b8" stroke-width="2"/>

  <!-- Data Subsystem -->
  <rect x="30" y="200" width="260" height="150" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" rx="6" filter="url(#shadow)"/>
  <rect x="30" y="200" width="260" height="30" fill="url(#grad-green)" rx="6"/>
  <text x="160" y="220" font-family="system-ui, sans-serif" font-size="13" font-weight="700" fill="#ffffff" text-anchor="middle">DATA SUBSYSTEM</text>
  <text x="45" y="250" font-family="monospace" font-size="11" fill="#334155">&bull; ps10m.data.CodeDataset</text>
  <text x="45" y="270" font-family="system-ui, sans-serif" font-size="11" fill="#64748b">  Prompt/Completion &lt;user&gt;/&lt;asst&gt;</text>
  <text x="45" y="295" font-family="monospace" font-size="11" fill="#334155">&bull; ps10m.data.Collator</text>
  <text x="45" y="315" font-family="system-ui, sans-serif" font-size="11" fill="#64748b">  Batch Stacking [B, T], -100 Labels</text>
  <text x="45" y="335" font-family="monospace" font-size="11" fill="#334155">&bull; SentencePiece (8192 Vocab)</text>

  <!-- Model Subsystem -->
  <rect x="310" y="200" width="300" height="150" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" rx="6" filter="url(#shadow)"/>
  <rect x="310" y="200" width="300" height="30" fill="url(#grad-purple)" rx="6"/>
  <text x="460" y="220" font-family="system-ui, sans-serif" font-size="13" font-weight="700" fill="#ffffff" text-anchor="middle">MODEL SUBSYSTEM (PS-10M)</text>
  <text x="325" y="250" font-family="monospace" font-size="11" fill="#334155">&bull; TokenEmbedding (8192, 256)</text>
  <text x="325" y="272" font-family="monospace" font-size="11" fill="#334155">&bull; 10x TransformerBlock</text>
  <text x="325" y="292" font-family="system-ui, sans-serif" font-size="11" fill="#64748b">  RMSNorm &bull; CausalAttention (RoPE) &bull; SwiGLU</text>
  <text x="325" y="314" font-family="monospace" font-size="11" fill="#334155">&bull; Final RMSNorm (256)</text>
  <text x="325" y="334" font-family="monospace" font-size="11" fill="#334155">&bull; LMHead (Tied to Embedding: 10.0M)</text>

  <!-- Generation Subsystem -->
  <rect x="630" y="200" width="260" height="150" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" rx="6" filter="url(#shadow)"/>
  <rect x="630" y="200" width="260" height="30" fill="url(#grad-amber)" rx="6"/>
  <text x="760" y="220" font-family="system-ui, sans-serif" font-size="13" font-weight="700" fill="#ffffff" text-anchor="middle">INFERENCE / GENERATION</text>
  <text x="645" y="250" font-family="monospace" font-size="11" fill="#334155">&bull; generate_tokens / generate_text</text>
  <text x="645" y="272" font-family="monospace" font-size="11" fill="#334155">&bull; Repetition Penalty (1.1x)</text>
  <text x="645" y="292" font-family="monospace" font-size="11" fill="#334155">&bull; Temperature & Top-K Sampling</text>
  <text x="645" y="312" font-family="monospace" font-size="11" fill="#334155">&bull; Top-P (Nucleus) Sampling</text>
  <text x="645" y="332" font-family="monospace" font-size="11" fill="#334155">&bull; should_stop (EOS / &lt;user&gt;)</text>

  <!-- Training & Optimization Lower Tier -->
  <rect x="30" y="375" width="860" height="85" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" rx="6" filter="url(#shadow)"/>
  <text x="45" y="398" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#64748b">TRAINING & OPTIMIZATION SUBSYSTEM (ps10m.training.Trainer)</text>
  <text x="45" y="425" font-family="system-ui, sans-serif" font-size="12" fill="#334155">
    <tspan font-weight="600" fill="#1e3a8a">Forward/Loss:</tspan> causal_language_model_loss (Shifted Logits/Labels)  |  
    <tspan font-weight="600" fill="#065f46">Precision:</tspan> AMP fp16 + GradScaler (CUDA / DirectML / CPU)
  </text>
  <text x="45" y="445" font-family="system-ui, sans-serif" font-size="12" fill="#334155">
    <tspan font-weight="600" fill="#4c1d95">Optimization:</tspan> AdamW (2D Decay 0.1, 1D No-decay) + Cosine Warmup Scheduler  |  
    <tspan font-weight="600" fill="#78350f">State:</tspan> Checkpoint serialization (latest.pt)
  </text>
</svg>
"""

TRANSFORMER_BLOCK_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 500" width="100%" class="diagram-svg">
  <defs>
    <linearGradient id="norm-grad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0284c7"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <linearGradient id="attn-grad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#4f46e5"/>
      <stop offset="100%" stop-color="#818cf8"/>
    </linearGradient>
    <linearGradient id="ffn-grad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#9333ea"/>
      <stop offset="100%" stop-color="#c084fc"/>
    </linearGradient>
    <marker id="arrow" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
    </marker>
  </defs>

  <!-- Background Canvas -->
  <rect width="880" height="500" fill="#f8fafc" rx="8" stroke="#e2e8f0"/>

  <!-- Left Side: TransformerBlock Container -->
  <rect x="40" y="40" width="380" height="420" fill="#ffffff" stroke="#94a3b8" stroke-dasharray="6" rx="8"/>
  <text x="55" y="65" font-family="system-ui, sans-serif" font-size="14" font-weight="700" fill="#334155">TransformerBlock (x10 Layers)</text>
  <text x="55" y="82" font-family="system-ui, sans-serif" font-size="11" fill="#64748b">Pre-Norm Architecture with Residual Streams</text>

  <!-- Input -->
  <text x="230" y="445" font-family="monospace" font-size="12" font-weight="600" fill="#0f172a" text-anchor="middle">Input Tensor x [Batch, Seq, 256]</text>
  <line x1="230" y1="430" x2="230" y2="395" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Input RMSNorm -->
  <rect x="130" y="360" width="200" height="35" fill="url(#norm-grad)" rx="4"/>
  <text x="230" y="382" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#ffffff" text-anchor="middle">Input RMSNorm (eps=1e-6)</text>

  <!-- Attention -->
  <line x1="230" y1="360" x2="230" y2="325" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>
  <rect x="100" y="275" width="260" height="50" fill="url(#attn-grad)" rx="4"/>
  <text x="230" y="297" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#ffffff" text-anchor="middle">CausalSelfAttention + RoPE</text>
  <text x="230" y="313" font-family="system-ui, sans-serif" font-size="10" fill="#e0e7ff" text-anchor="middle">8 Heads (d_k=32) | Rotary Embedding | Upper Causal Mask</text>

  <!-- Residual 1 Add -->
  <line x1="230" y1="275" x2="230" y2="245" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>
  <circle cx="230" cy="235" r="12" fill="#f1f5f9" stroke="#475569" stroke-width="2"/>
  <text x="230" y="240" font-family="system-ui, sans-serif" font-size="16" font-weight="700" fill="#1e293b" text-anchor="middle">+</text>
  <!-- Residual 1 Bypass Line -->
  <path d="M 230 415 L 70 415 L 70 235 L 218 235" fill="none" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Post Attention RMSNorm -->
  <line x1="230" y1="223" x2="230" y2="195" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>
  <rect x="130" y="160" width="200" height="35" fill="url(#norm-grad)" rx="4"/>
  <text x="230" y="182" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#ffffff" text-anchor="middle">Post-Attention RMSNorm</text>

  <!-- SwiGLU FeedForward -->
  <line x1="230" y1="160" x2="230" y2="125" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>
  <rect x="100" y="75" width="260" height="50" fill="url(#ffn-grad)" rx="4"/>
  <text x="230" y="97" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#ffffff" text-anchor="middle">SwiGLU Feed-Forward Network</text>
  <text x="230" y="113" font-family="system-ui, sans-serif" font-size="10" fill="#fae8ff" text-anchor="middle">Gate (688), Up (688), Down (256) | SiLU Activation</text>

  <!-- Residual 2 Add -->
  <line x1="230" y1="75" x2="230" y2="45" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>
  <circle cx="230" cy="35" r="12" fill="#f1f5f9" stroke="#475569" stroke-width="2"/>
  <text x="230" y="40" font-family="system-ui, sans-serif" font-size="16" font-weight="700" fill="#1e293b" text-anchor="middle">+</text>
  <!-- Residual 2 Bypass Line -->
  <path d="M 230 215 L 70 215 L 70 35 L 218 35" fill="none" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Right Side: Detailed SwiGLU and Attention Deep-Dive -->
  <rect x="460" y="40" width="380" height="200" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" rx="6"/>
  <text x="475" y="65" font-family="system-ui, sans-serif" font-size="13" font-weight="700" fill="#9333ea">SwiGLU Component Architecture</text>
  <text x="475" y="85" font-family="monospace" font-size="11" fill="#475569">Formula: Down( SiLU(Gate(x)) * Up(x) )</text>
  <rect x="475" y="100" width="100" height="35" fill="#f3e8ff" stroke="#c084fc" rx="4"/>
  <text x="525" y="122" font-family="monospace" font-size="11" fill="#6b21a8" text-anchor="middle">Gate: 256&rarr;688</text>
  <rect x="590" y="100" width="80" height="35" fill="#f3e8ff" stroke="#c084fc" rx="4"/>
  <text x="630" y="122" font-family="monospace" font-size="11" fill="#6b21a8" text-anchor="middle">SiLU()</text>
  <rect x="685" y="100" width="100" height="35" fill="#f3e8ff" stroke="#c084fc" rx="4"/>
  <text x="735" y="122" font-family="monospace" font-size="11" fill="#6b21a8" text-anchor="middle">Up: 256&rarr;688</text>
  <rect x="525" y="155" width="220" height="35" fill="#e9d5ff" stroke="#9333ea" rx="4"/>
  <text x="635" y="177" font-family="monospace" font-size="11" font-weight="600" fill="#581c87" text-anchor="middle">Down Projection: 688 &rarr; 256</text>
  <text x="475" y="220" font-family="system-ui" font-size="11" fill="#64748b">Params per block: 3 * (256 * 688) = 528,384 params</text>

  <!-- Right Side Bottom: RoPE Geometry -->
  <rect x="460" y="260" width="380" height="200" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" rx="6"/>
  <text x="475" y="285" font-family="system-ui, sans-serif" font-size="13" font-weight="700" fill="#4f46e5">Rotary Position Embedding (RoPE)</text>
  <text x="475" y="305" font-family="system-ui" font-size="11" fill="#475569">Givens 2D rotation on paired attention coordinates:</text>
  <rect x="475" y="320" width="350" height="70" fill="#eef2ff" stroke="#818cf8" rx="4"/>
  <text x="485" y="342" font-family="monospace" font-size="11" fill="#312e81">q_rot = (q * cos) + (rotate_half(q) * sin)</text>
  <text x="485" y="362" font-family="monospace" font-size="11" fill="#312e81">k_rot = (k * cos) + (rotate_half(k) * sin)</text>
  <text x="485" y="380" font-family="monospace" font-size="10" fill="#4338ca">rotate_half: [-x_2, x_1, -x_4, x_3, ...]</text>
  <text x="475" y="415" font-family="system-ui" font-size="11" fill="#64748b">&bull; Precomputed frequencies cached up to max_seq_len=2048</text>
  <text x="475" y="435" font-family="system-ui" font-size="11" fill="#64748b">&bull; Relative distance preservation: &lang;R_m q, R_n k&rang; = q^T R_{n-m} k</text>
</svg>
"""

TRAINING_PIPELINE_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 360" width="100%" class="diagram-svg">
  <defs>
    <linearGradient id="train-grad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#047857"/>
      <stop offset="100%" stop-color="#10b981"/>
    </linearGradient>
    <marker id="arrow-green" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#047857"/>
    </marker>
  </defs>

  <rect width="900" height="360" fill="#f8fafc" rx="8" stroke="#e2e8f0"/>
  <text x="30" y="35" font-family="system-ui, sans-serif" font-size="14" font-weight="700" fill="#0f172a">TRAINING LOOP & GRADIENT FLOW</text>

  <!-- Step 1: Batch Loading -->
  <rect x="30" y="60" width="150" height="110" fill="#ffffff" stroke="#cbd5e1" rx="6"/>
  <rect x="30" y="60" width="150" height="24" fill="#047857" rx="6"/>
  <text x="105" y="77" font-family="system-ui" font-size="11" font-weight="700" fill="#ffffff" text-anchor="middle">1. Batch Ingestion</text>
  <text x="40" y="102" font-family="monospace" font-size="10" fill="#334155">input_ids: [B, T]</text>
  <text x="40" y="120" font-family="monospace" font-size="10" fill="#334155">labels: [B, T]</text>
  <text x="40" y="138" font-family="system-ui" font-size="10" fill="#64748b">DataLoader (B=4)</text>
  <text x="40" y="154" font-family="system-ui" font-size="10" fill="#64748b">Labels mask: -100</text>

  <line x1="180" y1="115" x2="208" y2="115" stroke="#047857" stroke-width="2" marker-end="url(#arrow-green)"/>

  <!-- Step 2: Forward Pass & AMP -->
  <rect x="210" y="60" width="150" height="110" fill="#ffffff" stroke="#cbd5e1" rx="6"/>
  <rect x="210" y="60" width="150" height="24" fill="#047857" rx="6"/>
  <text x="285" y="77" font-family="system-ui" font-size="11" font-weight="700" fill="#ffffff" text-anchor="middle">2. Forward & AMP</text>
  <text x="220" y="102" font-family="monospace" font-size="10" fill="#334155">torch.autocast</text>
  <text x="220" y="120" font-family="system-ui" font-size="10" fill="#64748b">CUDA: float16</text>
  <text x="220" y="138" font-family="system-ui" font-size="10" fill="#64748b">CPU/DirectML: fp32</text>
  <text x="220" y="154" font-family="monospace" font-size="10" fill="#334155">Logits: [B, T, 8192]</text>

  <line x1="360" y1="115" x2="388" y2="115" stroke="#047857" stroke-width="2" marker-end="url(#arrow-green)"/>

  <!-- Step 3: Shifted Loss -->
  <rect x="390" y="60" width="150" height="110" fill="#ffffff" stroke="#cbd5e1" rx="6"/>
  <rect x="390" y="60" width="150" height="24" fill="#047857" rx="6"/>
  <text x="465" y="77" font-family="system-ui" font-size="11" font-weight="700" fill="#ffffff" text-anchor="middle">3. Causal LM Loss</text>
  <text x="400" y="102" font-family="monospace" font-size="10" fill="#334155">logits[:, :-1]</text>
  <text x="400" y="120" font-family="monospace" font-size="10" fill="#334155">labels[:, 1:]</text>
  <text x="400" y="138" font-family="system-ui" font-size="10" fill="#64748b">CrossEntropyLoss</text>
  <text x="400" y="154" font-family="system-ui" font-size="10" fill="#64748b">ignore_index=-100</text>

  <line x1="540" y1="115" x2="568" y2="115" stroke="#047857" stroke-width="2" marker-end="url(#arrow-green)"/>

  <!-- Step 4: Backward & Scaler -->
  <rect x="570" y="60" width="150" height="110" fill="#ffffff" stroke="#cbd5e1" rx="6"/>
  <rect x="570" y="60" width="150" height="24" fill="#047857" rx="6"/>
  <text x="645" y="77" font-family="system-ui" font-size="11" font-weight="700" fill="#ffffff" text-anchor="middle">4. Scaled Backward</text>
  <text x="580" y="102" font-family="monospace" font-size="10" fill="#334155">loss / accum_steps</text>
  <text x="580" y="120" font-family="monospace" font-size="10" fill="#334155">scaler.scale().bwd</text>
  <text x="580" y="138" font-family="system-ui" font-size="10" fill="#64748b">Gradient Accum</text>
  <text x="580" y="154" font-family="system-ui" font-size="10" fill="#64748b">unscale_(optimizer)</text>

  <line x1="720" y1="115" x2="748" y2="115" stroke="#047857" stroke-width="2" marker-end="url(#arrow-green)"/>

  <!-- Step 5: Optimization & Schedule -->
  <rect x="750" y="60" width="125" height="110" fill="#ffffff" stroke="#cbd5e1" rx="6"/>
  <rect x="750" y="60" width="125" height="24" fill="#047857" rx="6"/>
  <text x="812" y="77" font-family="system-ui" font-size="11" font-weight="700" fill="#ffffff" text-anchor="middle">5. Step & Update</text>
  <text x="758" y="102" font-family="monospace" font-size="10" fill="#334155">clip_grad_norm_</text>
  <text x="758" y="120" font-family="monospace" font-size="10" fill="#334155">scaler.step(opt)</text>
  <text x="758" y="138" font-family="monospace" font-size="10" fill="#334155">scheduler.step()</text>
  <text x="758" y="154" font-family="system-ui" font-size="10" fill="#64748b">Cosine Anneal</text>

  <!-- Lower Section: Periodic Triggers -->
  <rect x="30" y="200" width="845" height="135" fill="#ffffff" stroke="#cbd5e1" rx="6"/>
  <text x="45" y="225" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#475569">PERIODIC TRAINING TRIGGERS & MONITORING</text>

  <rect x="45" y="240" width="250" height="75" fill="#f8fafc" stroke="#e2e8f0" rx="4"/>
  <text x="55" y="260" font-family="system-ui" font-size="11" font-weight="700" fill="#0f172a">LoggingCallback (step % 10)</text>
  <text x="55" y="280" font-family="monospace" font-size="10" fill="#334155">loss, lr, tokens_seen</text>
  <text x="55" y="298" font-family="monospace" font-size="10" fill="#64748b">ThroughputMeter (tokens/sec)</text>

  <rect x="325" y="240" width="250" height="75" fill="#f8fafc" stroke="#e2e8f0" rx="4"/>
  <text x="335" y="260" font-family="system-ui" font-size="11" font-weight="700" fill="#0f172a">Evaluation (step % eval_every)</text>
  <text x="335" y="280" font-family="monospace" font-size="10" fill="#334155">evaluate_model(val_loader)</text>
  <text x="335" y="298" font-family="monospace" font-size="10" fill="#64748b">Validation Loss & Perplexity</text>

  <rect x="605" y="240" width="250" height="75" fill="#f8fafc" stroke="#e2e8f0" rx="4"/>
  <text x="615" y="260" font-family="system-ui" font-size="11" font-weight="700" fill="#0f172a">Checkpointing (step % save_every)</text>
  <text x="615" y="280" font-family="monospace" font-size="10" fill="#334155">save_checkpoint("step_X.pt")</text>
  <text x="615" y="298" font-family="monospace" font-size="10" fill="#64748b">Saves weights, opt, sched, state</text>
</svg>
"""

# -----------------------------------------------------------------------------
# HTML Template Assembly
# -----------------------------------------------------------------------------

HTML_TEMPLATE = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>PS-10M Technical Architecture Specification</title>
  <style>
    @page {{
      size: A4;
      margin: 18mm 16mm 18mm 16mm;
      @bottom-right {{
        content: counter(page);
        font-family: system-ui, -apple-system, sans-serif;
        font-size: 9pt;
        color: #64748b;
      }}
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      font-size: 10pt;
      line-height: 1.55;
      color: #1e293b;
      background: #ffffff;
      margin: 0;
      padding: 0;
    }}
    h1, h2, h3, h4 {{
      color: #0f172a;
      font-weight: 700;
      page-break-after: avoid;
    }}
    h1 {{
      font-size: 22pt;
      line-height: 1.2;
      border-bottom: 2px solid #0284c7;
      padding-bottom: 6px;
      margin-top: 0;
      margin-bottom: 12px;
    }}
    h2 {{
      font-size: 14pt;
      border-bottom: 1px solid #cbd5e1;
      padding-bottom: 4px;
      margin-top: 22px;
      margin-bottom: 10px;
      color: #0369a1;
    }}
    h3 {{
      font-size: 11pt;
      margin-top: 14px;
      margin-bottom: 6px;
      color: #1e293b;
    }}
    p, ul, ol {{
      margin-top: 0;
      margin-bottom: 8px;
    }}
    li {{
      margin-bottom: 3px;
    }}
    code {{
      font-family: "Cascadia Code", Consolas, "Courier New", monospace;
      font-size: 8.8pt;
      background-color: #f1f5f9;
      color: #0f172a;
      padding: 1px 4px;
      border-radius: 3px;
    }}
    pre {{
      font-family: "Cascadia Code", Consolas, "Courier New", monospace;
      font-size: 8.2pt;
      line-height: 1.4;
      background-color: #0f172a;
      color: #f8fafc;
      padding: 10px 12px;
      border-radius: 5px;
      overflow-x: auto;
      page-break-inside: avoid;
      margin-bottom: 10px;
    }}
    pre code {{
      background-color: transparent;
      color: inherit;
      padding: 0;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 12px;
      font-size: 8.8pt;
      page-break-inside: avoid;
    }}
    th, td {{
      border: 1px solid #cbd5e1;
      padding: 6px 8px;
      text-align: left;
    }}
    th {{
      background-color: #f8fafc;
      font-weight: 700;
      color: #0f172a;
    }}
    tr:nth-child(even) {{
      background-color: #f8fafc;
    }}
    .callout {{
      border-left: 4px solid #0284c7;
      background-color: #f0f9ff;
      padding: 8px 12px;
      margin-bottom: 10px;
      border-radius: 0 4px 4px 0;
      page-break-inside: avoid;
    }}
    .callout-warning {{
      border-left-color: #f59e0b;
      background-color: #fffbeb;
    }}
    .diagram-container {{
      margin: 14px 0;
      text-align: center;
      page-break-inside: avoid;
    }}
    .diagram-svg {{
      max-width: 100%;
      height: auto;
      display: block;
      margin: 0 auto;
    }}
    .page-break {{
      page-break-before: always;
    }}
    .badge {{
      display: inline-block;
      font-size: 7.5pt;
      font-weight: 700;
      padding: 2px 6px;
      border-radius: 3px;
      background: #e2e8f0;
      color: #334155;
    }}
    .badge-primary {{
      background: #0284c7;
      color: #ffffff;
    }}
  </style>
</head>
<body>

  <!-- TITLE & METADATA -->
  <h1>PS-10M: Technical Architecture & System Specification</h1>
  <div style="font-size: 9pt; color: #64748b; margin-bottom: 16px;">
    <strong>Classification:</strong> Authoritative Technical Specification & Codebase Reference<br>
    <strong>Target System:</strong> PS-10M Compact Local Causal Code Generation Model (~10.0M Parameters)<br>
    <strong>Primary Scope:</strong> Python & C++ Algorithmic Code Synthesis, Offline Training, and Interactive Decoding
  </div>

  <div class="callout">
    <strong>Executive Summary:</strong> PS-10M is a 10,007,808 parameter decoder-only transformer engineered specifically for localized developer assistance. It integrates RoPE, RMSNorm, SwiGLU, and weight tying to achieve state-of-the-art transformer architecture parity within a constrained footprint that trains and infers on commodity consumer hardware without external APIs.
  </div>

  <!-- SECTION 1 -->
  <h2>1. Project Overview</h2>
  <p>The <strong>PS-10M</strong> project is a complete, self-contained implementation of a modern causal decoder language model tailored for local programming assistance. Rather than deploying oversized general-purpose weights, PS-10M focuses on predictable offline execution, deterministic code validation, and efficient local training loops.</p>
  <ul>
    <li><strong>Parameter Budget:</strong> Exactly 10,007,808 parameters (+0.078% error from 10.0M design target).</li>
    <li><strong>Vocabulary & Tokenization:</strong> 8,192 Byte Pair Encoding (BPE) subwords with byte-fallback and specialized control tokens (<code>&lt;user&gt;</code>, <code>&lt;assistant&gt;</code>, <code>&lt;tool&gt;</code>, <code>&lt;tool_result&gt;</code>).</li>
    <li><strong>Core Architecture:</strong> 10 layers, 256 hidden dimension, 8 attention heads, 688 SwiGLU intermediate dimension, RMSNorm, and Rotary Positional Encodings (RoPE).</li>
    <li><strong>Tooling & Runtime:</strong> Standalone Python 3.11+ ecosystem built on PyTorch, SentencePiece, and Pydantic v2.</li>
  </ul>

  <!-- SECTION 2 -->
  <h2>2. Complete Code Structure</h2>
  <p>The repository maintains strict architectural separation between configurations, neural components, data preparation, training engines, generation strategies, and evaluation harnesses:</p>
  <pre><code>local_model/
├── configs/model/ps10m.yaml          # Declarative YAML hyperparameter manifest
├── src/ps10m/
│   ├── config/                       # Pydantic schemas & YAML validation loader
│   ├── model/                        # PyTorch nn.Module layers (Attention, RoPE, SwiGLU, Norm)
│   ├── tokenizer/                    # SentencePieceTokenizer wrapper & BPE integration
│   ├── data/                         # CodeDataset (prompt/completion), Collator, TokenDataset
│   ├── training/                     # Trainer engine, AMP scaler, AdamW, Cosine scheduler, Checkpoint
│   ├── generation/                   # Autoregressive decoding (Top-P, Top-K, temp, repetition penalty)
│   └── evaluation/                   # Python AST parser, C++ bracket checker, Sandboxed execution
├── scripts/
│   ├── data/                         # Cleaning, deduplication, dataset mixing, splitting
│   ├── tokenizer/                    # Corpus generation & SentencePiece trainer runner
│   ├── training/train.py             # Model training entry point CLI
│   ├── evaluation/evaluate_code.py   # Benchmark execution and syntax validation CLI
│   └── inference/chat.py             # Multi-turn interactive terminal coding assistant
└── tests/
    ├── unit/test_architecture.py     # Parameter validation and weight tying tests
    ├── unit/test_config.py           # Configuration schema and divisibility tests
    └── integration/training/         # End-to-end forward/backward/checkpoint integration smoke test</code></pre>

  <!-- SECTION 3 -->
  <h2>3. System Architecture</h2>
  <p>The system operates across six decoupled subsystems: User Interface, Configuration, Data, Model, Training, and Generation.</p>
  <div class="diagram-container">
    {SYSTEM_ARCHITECTURE_SVG}
  </div>

  <!-- SECTION 4 -->
  <div class="page-break"></div>
  <h2>4. Model Architecture & Mathematical Formulations</h2>
  <p>PS-10M adheres to pre-layer normalization causal transformer principles with rotary position embeddings and bilinear gated activations:</p>

  <div class="diagram-container">
    {TRANSFORMER_BLOCK_SVG}
  </div>

  <h3>4.1 Architectural Specifications & Parameters</h3>
  <table>
    <thead>
      <tr>
        <th>Component</th>
        <th>Dimension / Configuration</th>
        <th>Parameter Count</th>
        <th>Mathematical Formulation</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Token Embedding</strong></td>
        <td><code>vocab=8192, hidden=256</code></td>
        <td>2,097,152</td>
        <td><code>E = Embedding(8192, 256)</code></td>
      </tr>
      <tr>
        <td><strong>Attention Q, K, V, Out</strong></td>
        <td><code>4 * (256 &times; 256)</code> per block (10 blocks)</td>
        <td>2,621,440</td>
        <td><code>Q=xW_q, K=xW_k, V=xW_v, Out=xW_o</code></td>
      </tr>
      <tr>
        <td><strong>SwiGLU MLP</strong></td>
        <td><code>3 * (256 &times; 688)</code> per block (10 blocks)</td>
        <td>5,283,840</td>
        <td><code>Down( SiLU(Gate(x)) &odot; Up(x) )</code></td>
      </tr>
      <tr>
        <td><strong>RMSNorm Layers</strong></td>
        <td><code>2 * 256</code> per block (10 blocks) + <code>256</code> final</td>
        <td>5,376</td>
        <td><code>x / sqrt(mean(x^2) + &epsilon;) &odot; &gamma;</code></td>
      </tr>
      <tr>
        <td><strong>LM Output Head</strong></td>
        <td><code>hidden=256, vocab=8192</code></td>
        <td><strong>0</strong> (Tied to Embedding)</td>
        <td><code>logits = h_final &times; W_emb^T</code></td>
      </tr>
      <tr>
        <td><strong>Total Parameters</strong></td>
        <td><strong>PS10MModel Complete Network</strong></td>
        <td><strong>10,007,808</strong></td>
        <td><strong>Target: 10,000,000 (Error: +0.078%)</strong></td>
      </tr>
    </tbody>
  </table>

  <!-- SECTION 5 -->
  <h2>5. Data Ingestion & Preprocessing Pipeline</h2>
  <p>The data pipeline safely ingest raw coding problems, cleans them while strictly preserving code indentation, deduplicates records via cryptographic hashing, and structures them into causal target sequences:</p>
  <ul>
    <li><strong>Whitespace Normalization:</strong> Strips trailing whitespace per line and carriage returns (<code>\r\n &rarr; \n</code>), but strictly preserves leading indentation essential for Python syntax.</li>
    <li><strong>Deduplication:</strong> Calculates deterministic SHA-256 hashes on normalized content to discard duplicate items.</li>
    <li><strong>Instruction Wrapping:</strong> Formats samples into uniform dialogue structures:
      <pre><code>&lt;user&gt;\n{{prompt}}\n&lt;assistant&gt;\n{{completion}}</code></pre>
    </li>
    <li><strong>Label Masking:</strong> Target tensors set padding indices and user prompt tokens to <code>-100</code> so loss backpropagation is calculated exclusively on code completion tokens.</li>
  </ul>

  <!-- SECTION 6 -->
  <div class="page-break"></div>
  <h2>6. Training Engine & Optimization Loop</h2>
  <p>The training engine (<code>ps10m.training.Trainer</code>) implements production-oriented gradient management with automated mixed precision:</p>

  <div class="diagram-container">
    {TRAINING_PIPELINE_SVG}
  </div>

  <h3>6.1 Training Configurations & Hyperparameters</h3>
  <table>
    <thead>
      <tr><th>Hyperparameter</th><th>Default Value</th><th>Functional Role</th></tr>
    </thead>
    <tbody>
      <tr><td><code>learning_rate</code></td><td><code>3e-4</code></td><td>Peak learning rate reached after linear warmup</td></tr>
      <tr><td><code>warmup_steps</code></td><td><code>min(steps, steps // 10)</code></td><td>Gradual linear warmup preventing early optimization divergence</td></tr>
      <tr><td><code>lr_scheduler</code></td><td><code>CosineAnnealing</code></td><td>Decays learning rate to 10% of peak over total training steps</td></tr>
      <tr><td><code>weight_decay</code></td><td><code>0.1</code></td><td>Applied to 2D+ tensors (weights); 1D tensors (RMSNorm &gamma;) receive 0.0</td></tr>
      <tr><td><code>max_grad_norm</code></td><td><code>1.0</code></td><td>Gradient clipping threshold preventing exploding gradients</td></tr>
      <tr><td><code>gradient_accumulation</code></td><td><code>1</code> (CLI configurable)</td><td>Simulates larger effective batch sizes in memory-constrained setups</td></tr>
      <tr><td><code>autocast / AMP</code></td><td><code>fp16 + GradScaler</code></td><td>Accelerates CUDA forward passes while protecting against fp16 underflow</td></tr>
    </tbody>
  </table>

  <!-- SECTION 7 -->
  <h2>7. Inference & Autoregressive Decoding Engine</h2>
  <p>The generation pipeline provides multiple sampling and truncation controls for fluency and structure:</p>
  <ul>
    <li><strong>Repetition Penalty:</strong> Suppresses tokens previously present in the generated history:
      <code>z_k' = z_k / r (if z_k &gt; 0) else z_k * r</code> (Default: <code>1.1</code>).</li>
    <li><strong>Temperature Scaling:</strong> Adjusts probability sharpness: <code>z'' = z' / T</code> (Default: <code>0.2 - 0.8</code>).</li>
    <li><strong>Top-K Truncation:</strong> Restricts sampling to the top <code>K</code> highest probability tokens (Default: <code>50</code>).</li>
    <li><strong>Top-P (Nucleus) Truncation:</strong> Filters the dynamic cumulative distribution tail at probability threshold <code>P</code> (Default: <code>0.95</code>).</li>
    <li><strong>Termination Verification:</strong> Checks for End-of-Sequence token (<code>3</code>) or dialogue turn markers (<code>&lt;user&gt;</code>).</li>
  </ul>

  <!-- SECTION 8 -->
  <div class="page-break"></div>
  <h2>8. End-to-End Data Flow Trace</h2>
  <p>Traces the lifecycle of a user request through every function and tensor transformation:</p>
  <pre><code>1. User Input: "def add(a, b):"
2. Prompt Framing: "&lt;user&gt;\ndef add(a, b):\n&lt;assistant&gt;\n"
3. SentencePieceTokenizer.encode() &rarr; IDs: [2, 5, 23, 712, 14, 189, 442, 6, 23]
4. Embedding Lookup: [1, 10] &rarr; [1, 10, 256]
5. Transformer Stack (10 Layers):
   ├── Pre-RMSNorm: [1, 10, 256] &rarr; [1, 10, 256]
   ├── CausalSelfAttention: Q, K rotated by RoPE; dot-product masked by upper triangular matrix
   ├── Residual Stream Addition: x = x + Attention(Norm(x))
   ├── Post-RMSNorm: [1, 10, 256] &rarr; [1, 10, 256]
   ├── SwiGLU Feed-Forward: x = x + Down( SiLU(Gate(x)) * Up(x) )
6. Final RMSNorm: [1, 10, 256]
7. LMHead Tied Projection: [1, 10, 256] @ Embedding.weight.T &rarr; Logits [1, 10, 8192]
8. Sampler: Slice [:, -1, :] &rarr; Repetition Penalty &rarr; Top-P/Top-K &rarr; Multinomial Sample &rarr; Next Token ID
9. Loop repeats until EOS or Max Tokens reached
10. SentencePieceTokenizer.decode() &rarr; Output String printed to terminal console</code></pre>

  <!-- SECTION 9 -->
  <h2>9. Verification & Safe Evaluation Suite</h2>
  <p>The evaluation harness (<code>scripts/evaluation/evaluate_code.py</code>) conducts three levels of automated testing:</p>
  <table>
    <thead>
      <tr><th>Evaluation Tier</th><th>Methodology</th><th>Scope & Target</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Perplexity & Loss</strong></td>
        <td>Language Modeling validation split cross-entropy</td>
        <td>Measures general predictive fluency on held-out code datasets</td>
      </tr>
      <tr>
        <td><strong>Static Syntax Check</strong></td>
        <td>Python <code>ast.parse()</code> & C++ bracket/comment state machine</td>
        <td>Validates code syntactical correctness without running execution</td>
      </tr>
      <tr>
        <td><strong>Sandboxed Execution</strong></td>
        <td><code>ThreadPoolExecutor</code> with restricted <code>__builtins__</code> and timeout</td>
        <td>Safely executes generated code against unit test assertions without destructive operations</td>
      </tr>
    </tbody>
  </table>

  <!-- SECTION 10 -->
  <h2>10. Quickstart Execution Reference</h2>
  <pre><code># 1. Install local editable package
pip install -e .

# 2. Train the 8,192-vocab SentencePiece tokenizer
python scripts/tokenizer/run_tokenizer_pipeline.py

# 3. Download & prepare mixed CodeAlpaca + Dolly dataset
python scripts/data/download_mixed_dataset.py

# 4. Train PS-10M model (500 steps test run)
python scripts/training/train.py --steps 500 --batch-size 4 --sequence-length 128 --train-data data/train.jsonl --val-data data/validation.jsonl

# 5. Evaluate code syntax and execution pass rates
python scripts/evaluation/evaluate_code.py --checkpoint checkpoints/latest.pt --val-data data/validation.jsonl

# 6. Launch interactive conversational coding assistant
python scripts/inference/chat.py --checkpoint checkpoints/latest.pt --temperature 0.3 --max-new-tokens 512</code></pre>

</body>
</html>
"""

# -----------------------------------------------------------------------------
# Compilation Engine
# -----------------------------------------------------------------------------

def find_browser_executable() -> str | None:
    """Find installed Microsoft Edge or Google Chrome executable."""
    candidates = [
        # Microsoft Edge
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe"),
        # Google Chrome
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ]

    for path in candidates:
        if Path(path).exists():
            return path
    return None


def main() -> None:
    print("=" * 60)
    print("PS-10M Technical Architecture Document & PDF Compiler")
    print("=" * 60)

    # 1. Ensure docs directory exists
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Write HTML document with embedded SVG diagrams
    print(f"Step 1: Writing styled HTML document to:\n  {HTML_OUTPUT_PATH}")
    with HTML_OUTPUT_PATH.open("w", encoding="utf-8") as f:
        f.write(HTML_TEMPLATE)
    print("  SUCCESS: HTML document written.")

    # 3. Locate Headless Browser for PDF compilation
    browser_exe = find_browser_executable()
    if not browser_exe:
        print("\nWARNING: Microsoft Edge or Chrome was not found at standard paths.")
        print(f"You can view and print the HTML file directly in any browser:\n  file:///{HTML_OUTPUT_PATH}")
        sys.exit(0)

    print(f"\nStep 2: Located browser executable:\n  {browser_exe}")
    print(f"Step 3: Compiling PDF to:\n  {PDF_OUTPUT_PATH} ...")

    # Command line arguments for headless PDF printing
    cmd = [
        browser_exe,
        "--headless",
        "--disable-gpu",
        "--run-all-compositor-stages-before-draw",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_OUTPUT_PATH}",
        str(HTML_OUTPUT_PATH.resolve()),
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if PDF_OUTPUT_PATH.exists():
            size_kb = PDF_OUTPUT_PATH.stat().st_size / 1024
            print(f"\nSUCCESS! PDF generated successfully: {PDF_OUTPUT_PATH} ({size_kb:.1f} KB)")
        else:
            print(f"\nFailed to create PDF. Browser output:\n{result.stderr}")
    except Exception as e:
        print(f"\nError running browser: {e}")
        print(f"You can still open {HTML_OUTPUT_PATH} in your browser and select Print -> Save as PDF.")


if __name__ == "__main__":
    main()
