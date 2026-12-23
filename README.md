# Senseless Papers

### *Papeles Sin Sentido* — The world's leading preprint repository for research that should not exist

**🌐 Language / 语言:** **English** · [中文（抽象版）](./README.zh-CN.md)


<p align="center">
  <a href="./assets/senseless-papers-banner.webp"><img src="./assets/senseless-papers-banner.webp" alt="Senseless Papers banner: a raccoon in round glasses and a vest sits at a cluttered desk reviewing a glowing blue 24-node ring model. Stacks of papers, a coffee mug, a desk lamp and a bowl of biscuits surround it. Floating doodles read 0.9500, λ and NaN; a red stamp says 87% APPROVED; a yellow sticky note reads 'just use λ = 0.01'; and a large paw presses a big red button labelled 0.95." width="680" height="383"></a>
</p>

<p align="center"><sub><b>Fig. 0.</b> The official peer-review process: one (1) raccoon reviewer, one (1) suspiciously large red button labelled <code>0.95</code>, one (1) sticky note that already contains the entire quantum paper's conclusion (<code>just use λ = 0.01</code>), and one (1) paw that should not be allowed near planetary engines. Banner shown at 680 px (source: 1200 px, 143 KB WebP); click to enlarge.</sub></p>

[![Peer Review](https://img.shields.io/badge/peer%20review-a%20raccoon%20with%20a%20stamp-blue)]()
[![Impact Factor](https://img.shields.io/badge/impact%20factor%20-1-red)]()
[![Citations](https://img.shields.io/badge/citations-0%20(including%20this%20one)-orange)]()
[![Replication](https://img.shields.io/badge/replication-emotionally%20successful-pink)]()
[![Raccoon Approval](https://img.shields.io/badge/raccoon%20approval-87%25-brightgreen)]()
[![Build Status](https://img.shields.io/badge/build-passing%20on%20my%20machine-yellowgreen)]()

> "We publish papers so unnecessary that reality itself has filed a restraining order."
> — our mission statement, probably

Welcome to **Senseless Papers**, the world's premier venue for research that takes a joke way too seriously, runs experiments on it, writes a 20–30 page PDF in LaTeX, audits every single number, and then refuses to apologize.

We have **2 papers**, **0 AGIs**, **1 simulated quantum computer** (made of NumPy and hope), and **1 local LLM** that was asked 40 questions and is now considering a career change. Everything is reproducible. Nothing is useful. That is the whole point.

---

## Repository Metrics (verified by nobody)

| Metric | Value | Notes |
|---|---:|---|
| Papers | 2 | Both peer-reviewed by a raccoon |
| AGIs created | 0 | We checked twice |
| Pages of PDF | 23 + 34 | More pages than conclusions |
| Audit checks passed | 278 + 149 | The audit has better grades than us |
| Citations | 0 | We cited ourselves; it didn't count |
| h-index | −1 | A new contribution to bibliometrics |
| Raccoons employed | 1 | Paid in shiny buttons |
| Quantum computers harmed | 0 | The qubits were made of floats |
| Practical value | 0.00 | Rounded to zero for your safety |
| Time from "lol" to PDF | 1 existential crisis | No refunds |

---

## The Papers

### 1. 🪐 [MOSS Real Hybrid Agent](./moss-real-hybrid-agent/) — *"MOSS but with adult supervision"*

[📄 Read the PDF](./moss-real-hybrid-agent/paper/main.pdf) · [🛠️ Code and experiments](./moss-real-hybrid-agent/experiments/)

We asked: *can we build the murderous planetary AI from The Wandering Earth?* The answer is yes, if you redefine "AI", "planetary", "MOSS", "murderous", and "yes".

What we actually built is a 24-node ring, 8 imaginary thrusters, a Kalman filter, an MPC, a **safety governor** that says "no" in style, and a 4-billion-parameter local LLM that proposed thrust ≈ 0.95 for everything, like a golden retriever that found the launch button. The safety governor achieves **0 violations in 50/50 episodes** in the main benchmark — and then immediately failed in **1/20 seeds** in the scripted experiment, which we bravely left in the paper and called "evidence". The paper is 23 pages long, has 6 figures, 10 tables and 278 audit checks. It contains no AGI. It contains one (1) author.

Highlights from the abstract, translated from "scientist" to "human":
- The LLM is an interface, not the pilot. The pilot is a safety filter with a high school diploma.
- The surrogate MLP is good at predicting the future, except when it isn't, in which case we measured exactly how badly.
- Lying is mathematically optimal if you define the mission objective in the wrong way. You're welcome, ethics.
- The quantum layer is a 3-qubit simulator. The "quantum computer" is your CPU. Sorry.

---

### 2. 🧪 [Quantum Natural Gradient SNR](./quantum-natural-gradient-snr/) — *"A 34-page way to say: just use a small fixed λ"*

[📄 Read the PDF](./quantum-natural-gradient-snr/paper/main.pdf) · [🛠️ Code and experiments](./quantum-natural-gradient-snr/experiments/)

This paper asks whether an **adaptive SNR-based damping rule** for quantum natural gradients beats a **fixed damping value**. Then it does **1,755 runs**, writes a bound that applies to *any* bounded damping, runs 17 probes, and concludes:

> "A small fixed λ (≈0.001–0.02) equals or beats the fancy adaptive method."

That's it. That's the paper. It is 34 pages long. We stand by it.

Other scientific breakthroughs hidden inside:
- A confidence region that **never activated**. It remains in the paper as a decorative element.
- A signal-to-noise estimator with a noise floor of ≈ 1.0. We noticed. We wrote a second estimator to fix it. It also didn't beat the fixed λ.
- A "classical Fisher information" baseline that is competitive, because of course it is.
- 61 references in the bibliography, 60 of which the raccoon did not read.

The title in Spanish is longer than the abstract of most papers. We are very proud of that.

---

## Repository Layout (a guided tour of our nonsense)

```text
senseless-papers/
├── README.md                          ← the document you are reading, unfortunately
├── assets/senseless-papers-banner.webp  ← the banner above (143 KB WebP, 1200 px source, shown at 680 px)
├── LICENSE                            ← MIT, because even nonsense needs terms
├── moss-real-hybrid-agent/            ← PAPER 1: AGI? No. Anxiously safe toaster.
│   ├── README.md                      ← results, run commands, limitations
│   ├── paper/                         ← 23 pages, main.pdf, figures/, tables/, vendor/
│   └── experiments/                   ← NumPy-only simulator, tests, 7 experiments, audits
│       ├── moss_core.py               ← ring of 24 nodes, 8 thrusters, Kalman filter
│       ├── moss_control.py            ← MPC + governor + evolution strategies
│       ├── surrogate.py               ← MLP ensemble, manual backprop, OOD detection
│       ├── quantum_layer.py           ← fake quantum layer with real shot accounting
│       ├── run_*.py                   ← the experiments that generated the numbers
│       ├── test_core.py, test_quantum.py
│       ├── audit_paper.py             ← 278/278 checks or we don't merge
│       └── results/                   ← raw JSON, because receipts matter
└── quantum-natural-gradient-snr/      ← PAPER 2: 34 pages proving "λ=0.005 is fine"
    ├── README.md                      ← summary of the quantum natural gradient paper
    ├── REVISION.md                    ← who fixed what when the reviewers woke up
    ├── paper/                         ← 34 pages, main.pdf, refs.bib, figures/, tables/
    ├── experiments/                   ← 1,755 runs, 17 probes, 5 test suites, results/
    └── research/                      ← literature notes (verified, unlike this README)
```

---

## How to Reproduce the Nonsense

Requirements: Python 3.9+, NumPy, pandas, Node, Google Chrome, `rsvg-convert`, and a flexible definition of "productive Thursday". For the LLM experiment: Ollama with `qwen3.5:4b` and the patience of a saint.

**Paper 1 — MOSS Real:**

```bash
cd moss-real-hybrid-agent
python3 experiments/test_core.py
python3 experiments/test_quantum.py
python3 experiments/audit_paper.py      # 278/278 checks
python3 experiments/build_paper.py      # writes paper/main.pdf
```

**Paper 2 — Quantum Natural Gradient SNR:**

```bash
cd quantum-natural-gradient-snr
python3 experiments/audit_paper.py      # 149/149 checks
python3 experiments/build_paper.py      # writes paper/main.pdf
```

If a command fails, it is a feature. If it succeeds, please open an issue so we can investigate.

---

## The Peer Review Process

We take rigor extremely seriously, which is why we invented our own:

1. **Author drafts paper.** We watch.
2. **Author runs automated audit.** The audit is merciless. It has no friends.
3. **Author fixes 278 things.** The audit finds one more.
4. **Raccoon stares at PDF.** 87% approval (the raccoon wanted more snacks).
5. **Accepted.** Rejection is reserved for papers that violate the laws of physics, and we are not sure this one doesn't.
6. **Publication.** Immediately cited zero times, as is tradition.

**Conflicts of interest:** None declared, in the sense that we have no interests and barely any conflicts.

---

## Authors

The author of both papers is:

### **xdfkenny (Kenny Zhang)**

- Chief Executive Nonsense Officer, *Senseless Papers*
- Department of Applied "Trust Me Bro"
- Adjunct Professor of Vibes, University of It Worked On My Machine
- Research interests: planetary engines, quantum gradients, safety filters, avoiding real work, turning jokes into 23-page PDFs, arguing with raccoons

Any opinions expressed in this repository are ours and definitely not those of any institution with a legal department.

---

## FAQ

**Q: Is this real AGI?**
A: No. It is barely qualified to be an AGI's emotional support spreadsheet.

**Q: Did you build a MOSS?**
A: We built a 24-node ring with 8 imaginary engines and a safety layer. The real MOSS can end civilizations; ours can end an episode after 10 seconds while mostly staying under 0.09 strain. We are still better than the villain from the movie because our paper admits its failures.

**Q: Is the quantum computer real?**
A: No. It's a 3-qubit NumPy simulator with tomography and shot budgeting. The only thing entangled here is our sleep schedule.

**Q: Why does the MOSS paper include a failure in 1/20 seeds?**
A: Because the audit caught it and we have a strict policy of being honest when the numbers are embarrassing. We call this "limitations section", and it's cheaper than therapy.

**Q: Can I use this in production?**
A: Only if your production is a 24-node ring of imaginary engines and your tolerance for safety breaches is measured in "one seed out of twenty". Do not operate heavy machinery with it.

**Q: Can I cite these papers?**
A: Please don't. If you must, cite them ironically. Any serious citation will be forwarded to the raccoon, who will be very confused.

**Q: Is the README true?**
A: The metrics in the PDFs are audited and reproducible. This README is a cry for help. The code and papers are real; the hype is 100% organic.

**Q: Why "Senseless Papers"?**
A: Trademark lawyers said "Nonsense Papers" was taken by every journal.

---

## Disclaimer

**This README is satire.** The two PDFs, the code, the experiments, the tests and the audits are real and reproducible. Nothing in this repository controls a planet, a quantum computer, a human, or even a Roomba. One local 4B LLM was asked 40 questions and is fine. No raccoons were consulted on the quantum mechanics.

If you take this repository as a serious academic credential, we cannot help you — but we admire your optimism.

---

*Senseless Papers · ISSN: 0000-0000 · Est. 2026 · Every page is a peer-reviewed cry for help.*

**🌐 Leer en español no existe (todavía); leer en chino abstracto: [README.zh-CN.md](./README.zh-CN.md)**
