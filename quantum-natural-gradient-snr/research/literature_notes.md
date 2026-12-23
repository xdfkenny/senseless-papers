# Literature verification notes: optimization and trainability of parameterized quantum policies

**Checked:** 2026-12-22. **Scope:** 17 named candidates plus 3 verified 2024–2026 additions (entries 18–20). Primary sources checked: arXiv abstract/HTML pages, *Quantum* journal pages, APS, Nature, Springer, IEEE, and PMLR pages. Claims below are limited to what was verified on those pages; section 4 lists corrections and unresolved items.

## 1. Verified bibliography (numbered, BibTeX-ready info)

Citation keys are provided in brackets for direct use.

1. **[stokes2020quantum]** Stokes, J.; Izaac, J.; Killoran, N.; Carleo, G. “Quantum Natural Gradient.” *Quantum* **4**, 269 (2020). DOI: 10.22331/q-2020-05-25-269. arXiv:1909.02108. https://doi.org/10.22331/q-2020-05-25-269
2. **[meyer2023qnpg]** Meyer, N.; Scherer, D. D.; Plinge, A.; Mutschler, C.; Hartmann, M. J. “Quantum Natural Policy Gradients: Towards Sample-Efficient Reinforcement Learning.” *2023 IEEE International Conference on Quantum Computing and Engineering (QCE)*, vol. 2, pp. 36–41 (2023); QML@QCE 2023 workshop paper. DOI: 10.1109/QCE57702.2023.10181. arXiv:2304.13571. https://doi.org/10.1109/QCE57702.2023.10181
3. **[jerbi2021parametrized]** Jerbi, S.; Gyurik, C.; Marshall, S. C.; Briegel, H. J.; Dunjko, V. “Parametrized quantum policies for reinforcement learning.” *Advances in Neural Information Processing Systems* **34** (NeurIPS 2021), pp. 28362–28375. arXiv:2103.05577. https://proceedings.neurips.cc/paper/2021/hash/eec96a7f788e88184c0e713456026f3f-Abstract.html
4. **[sequeira2023policy]** Sequeira, A.; Santos, L. P.; Barbosa, L. S. “Policy gradients using variational quantum circuits.” *Quantum Machine Intelligence* **5**, 18 (2023). DOI: 10.1007/s42484-023-00101-8. arXiv:2203.10591. https://doi.org/10.1007/s42484-023-00101-8
5. **[meyer2024survey]** Meyer, N.; Ufrecht, C.; Periyasamy, M.; Scherer, D. D.; Plinge, A.; Mutschler, C. “A Survey on Quantum Reinforcement Learning.” arXiv:2211.03464v2 (2024; v1 2022), 83 pp. arXiv DOI: 10.48550/arXiv.2211.03464. No journal reference found. https://arxiv.org/abs/2211.03464
6. **[sequeira2024trainability]** Sequeira, A.; Santos, L. P.; Barbosa, L. S. “Trainability issues in quantum policy gradients.” *Machine Learning: Science and Technology* **5**, 035037 (2024). DOI: 10.1088/2632-2153/ad6830. arXiv:2406.09614. https://doi.org/10.1088/2632-2153/ad6830
7. **[koczor2022noisy]** Koczor, B.; Benjamin, S. C. “Quantum natural gradient generalized to noisy and nonunitary circuits.” *Physical Review A* **106**, 062416 (2022). DOI: 10.1103/PhysRevA.106.062416. arXiv:1912.08660 (arXiv title: “Quantum natural gradient generalised to noisy and non-unitary circuits”). https://doi.org/10.1103/PhysRevA.106.062416
8. **[fitzek2024qbang]** Fitzek, D.; Jonsson, R. S.; Dobrautz, W.; Schäfer, C. “Optimizing Variational Quantum Algorithms with qBang: Efficiently Interweaving Metric and Momentum to Navigate Flat Energy Landscapes.” *Quantum* **8**, 1313 (2024). DOI: 10.22331/q-2024-04-09-1313. arXiv:2304.13882. https://doi.org/10.22331/q-2024-04-09-1313
9. **[kolotouros2024rng]** Kolotouros, I.; Wallden, P. “Random Natural Gradient.” *Quantum* **8**, 1503 (2024). DOI: 10.22331/q-2024-10-22-1503. arXiv:2311.04135. https://doi.org/10.22331/q-2024-10-22-1503
10. **[haug2021optimal]** Haug, T.; Kim, M. S. “Optimal training of variational quantum algorithms without barren plateaus.” arXiv:2104.14543v3 (2021), 15 pp. arXiv DOI: 10.48550/arXiv.2104.14543. Preprint; no journal reference found. https://arxiv.org/abs/2104.14543
11. **[mcclean2018barren]** McClean, J. R.; Boixo, S.; Smelyanskiy, V. N.; Babbush, R.; Neven, H. “Barren plateaus in quantum neural network training landscapes.” *Nature Communications* **9**, 4812 (2018). DOI: 10.1038/s41467-018-07090-4. arXiv:1803.11173. https://doi.org/10.1038/s41467-018-07090-4
12. **[cerezo2021cost]** Cerezo, M.; Sone, A.; Volkoff, T.; Cincio, L.; Coles, P. J. “Cost Function Dependent Barren Plateaus in Shallow Parametrized Quantum Circuits.” *Nature Communications* **12**, 1791 (2021). DOI: 10.1038/s41467-021-21728-w. arXiv:2001.00550. https://doi.org/10.1038/s41467-021-21728-w
13. **[wang2021noise]** Wang, S.; Fontana, E.; Cerezo, M.; Sharma, K.; Sone, A.; Cincio, L.; Coles, P. J. “Noise-Induced Barren Plateaus in Variational Quantum Algorithms.” *Nature Communications* **12**, 6961 (2021). DOI: 10.1038/s41467-021-27045-6. arXiv:2007.14384. https://doi.org/10.1038/s41467-021-27045-6
14. **[cerezo2021vqa]** Cerezo, M.; Arrasmith, A.; Babbush, R.; Benjamin, S. C.; Endo, S.; Fujii, K.; McClean, J. R.; Mitarai, K.; Yuan, X.; Cincio, L.; Coles, P. J. “Variational Quantum Algorithms.” *Nature Reviews Physics* **3**, 625–644 (2021). DOI: 10.1038/s42254-021-00348-9. arXiv:2012.09265. https://doi.org/10.1038/s42254-021-00348-9
15. **[bharti2022nisq]** Bharti, K.; Cervera-Lierta, A.; Kyaw, T. H.; Haug, T.; Alperin-Lea, S.; Anand, A.; Degroote, M.; Heimonen, H.; Kottmann, J. S.; Menke, T.; Mok, W.-K.; Sim, S.; Kwek, L.-C.; Aspuru-Guzik, A. “Noisy intermediate-scale quantum (NISQ) algorithms.” *Reviews of Modern Physics* **94**, 015004 (2022). DOI: 10.1103/RevModPhys.94.015004. arXiv:2101.08448. https://doi.org/10.1103/RevModPhys.94.015004
16. **[dunjko2016quantum]** Dunjko, V.; Taylor, J. M.; Briegel, H. J. “Quantum-enhanced machine learning.” *Physical Review Letters* **117**, 130501 (2016). DOI: 10.1103/PhysRevLett.117.130501. arXiv:1610.08251. https://doi.org/10.1103/PhysRevLett.117.130501
17. **[meyer2024robustness]** Meyer, N.; Berberich, J.; Mutschler, C.; Scherer, D. D. “Robustness and Generalization in Quantum Reinforcement Learning via Lipschitz Regularization.” arXiv:2410.21117 (2024), 10 pp. arXiv DOI: 10.48550/arXiv.2410.21117. Preprint; no journal reference found. https://arxiv.org/abs/2410.21117

**Added 2024–2026 references**

18. **[kaldari2025qrl]** Kaldari, J.; Tariq, S.; Al-Kuwari, S.; Chen, S. Y.-C.; Chatzinotas, S.; Shin, H. “Quantum Reinforcement Learning: Recent Advances and Future Directions.” arXiv:2510.14595 (2025). arXiv DOI: 10.48550/arXiv.2510.14595. Survey preprint; no journal reference found. https://arxiv.org/abs/2510.14595
19. **[sequeira2024onnpg]** Sequeira, A.; Santos, L. P.; Barbosa, L. S. “On Quantum Natural Policy Gradients.” *IEEE Transactions on Quantum Engineering* **5**, 1–11 (2024), Art. no. 3102411. DOI: 10.1109/TQE.2024.3418094. arXiv:2401.08307. https://doi.org/10.1109/TQE.2024.3418094
20. **[xu2025accelerating]** Xu, Y.; Aggarwal, V. “Accelerating Quantum Reinforcement Learning with a Quantum Natural Policy Gradient Based Approach.” *Proceedings of the 42nd International Conference on Machine Learning (ICML 2025)*, PMLR **267**, 69059–69077. arXiv:2501.16243. https://proceedings.mlr.press/v267/xu25a.html

## 2. Key verified claims per paper

1. **Stokes et al. [1].** QNG is steepest descent in the quantum information geometry given by the real part of the Quantum Geometric Tensor (QGT), the Fubini–Study metric:
   $$G_{ij}(\theta)=\langle\partial_i\psi_\theta,\partial_j\psi_\theta\rangle-\langle\partial_i\psi_\theta,\psi_\theta\rangle\langle\psi_\theta,\partial_j\psi_\theta\rangle,\qquad g_{ij}(\theta)=\operatorname{Re}[G_{ij}(\theta)].$$
   The discrete update is defined by
   $$\theta_{t+1}=\arg\min_\theta\left[\langle\theta-\theta_t,\nabla\mathcal L(\theta_t)\rangle+\frac{1}{2\eta}\|\theta-\theta_t\|_{g(\theta_t)}^2\right],$$
   with first-order condition $g(\theta_t)(\theta_{t+1}-\theta_t)=-\eta\nabla\mathcal L(\theta_t)$ and solution $\theta_{t+1}=\theta_t-\eta g^{+}(\theta_t)\nabla\mathcal L(\theta_t)$ ($g^{+}$ pseudoinverse). The paper gives an efficient block-diagonal approximation of the QGT for layered circuits, solves the linear system directly for stability, and reports that diagonal/block-diagonal preconditioning can outperform vanilla gradient descent. In the classical Born-probability limit, $G_{ij}=\tfrac14 I_{ij}$ (Fisher information).

2. **Meyer et al. [2].** QNPG uses $\Delta\theta=g^{\dagger}(\theta)\nabla_\theta\mathcal L(\theta)$, where $g(\theta)$ is a diagonal or block-diagonal approximation of the Fubini–Study metric / quantum Fisher information matrix (QFIM), following [1]. To handle rank deficiency and improve stability, the paper solves $g(\theta)\eta=\nabla_\theta\mathcal L(\theta)$ by regularized least squares:
   $$\hat\eta_\xi=\arg\min_\eta\|g(\theta)\eta-\nabla_\theta\mathcal L(\theta)\|_2^2+\xi\|\eta\|_2^2.$$
   The policy is estimated from $K$ computational-basis shots as $\pi_\theta(a\mid s)\approx \frac1K\sum_k \mathbf 1[f_{\mathcal C}(b^{(k)})=a]$, and the batch update is $\Delta\theta=\frac{1}{BH}\sum_\tau\sum_t\eta_tG_t$, $\theta\leftarrow\theta+\alpha\Delta\theta$. Verified experiments: QNPG outperforms first-order QPG on ContextualBandits in convergence speed and stability and reduces sample complexity; a 12-qubit `ibmq_ehningen` run supports hardware feasibility, with the paper reporting the usual noise-induced degradation vs. simulation. Reported overhead in the 12-qubit simulated benchmark: 760 vs. 730 circuit evaluations per batch (≈4%).

3. **Jerbi et al. [3].** Proposes hybrid quantum–classical RL with parametrized quantum-circuit policies trained by classical policy-gradient updates ($\nabla_\theta\log\pi_\theta$). Reports effective training with very few qubits on standard benchmarks, and proves that such policies can solve certain learning tasks intractable for classical models under the classical hardness of discrete logarithm. **Author correction:** actual authors are Jerbi, Gyurik, Marshall, Briegel, Dunjko; the author set originally listed (Fiderer, Nautrup, Kübler) belongs to the separate paper “Quantum machine learning beyond kernel methods,” *Nat. Commun.* **14**, 517 (2023).

4. **Sequeira et al. [4].** A low-depth hardware-efficient ansatz is used as the RL policy; the paper shows an $\epsilon$-approximation of the policy gradient can be obtained with a logarithmic number of samples in the total parameter count. Empirically, the quantum policies behave similarly to or outperform typical classical neural networks on standard benchmarks and quantum control using a fraction of the parameters. It analyzes barren plateaus in quantum policy gradients via the spectrum of the Fisher information matrix.

5. **Meyer et al. [5].** Survey distinguishing (i) NISQ-era QRL using variational quantum circuits as function approximators inside an otherwise classical RL loop and (ii) QRL on future fault-tolerant hardware, including some algorithms with provable quantum advantage. Abstract-level scope only; v2 is dated 8 March 2024 and no journal venue is listed.

6. **Sequeira et al. [6].** Finds both standard barren plateaus (exponentially small gradients) and gradient explosion in PQC-based policies; the behavior depends on basis-state partitioning and the mapping of partitions to actions. For a polynomial number of actions, a trainable window is guaranteed with a polynomial number of measurements if a contiguous-like partitioning of basis states is used; validated on a multi-armed bandit.

7. **Koczor and Benjamin [7].** Generalizes QNG from pure unitary circuits to arbitrary mixed/pure states via completely positive maps, allowing noisy gates, measurements, and other nonunitary operations; the quantum Fisher information is the metric on density operators. A modification of error suppression by derangements (ESD) and virtual distillation (VD) yields an experimentally efficient QFI approximation via the Hilbert–Schmidt metric tensor; the paper proves that typical noisy-state geometry is approximately identical under the Hilbert–Schmidt and QFI metrics. Noisy-circuit simulations report significant gains over other variational methods.

8. **Fitzek et al. [8].** Introduces qBang, the quantum Broyden adaptive natural gradient: Broyden rank-1 updates approximate the QFIM while an Adam/momentum step normalizes gradients, reducing quantum evaluations. After initialization qBang requires only $\mathcal O(n_\theta)$ evaluations. Benchmarks on barren-plateau circuits, quantum chemistry, and max-cut show stable performance and clear gains on flat (but not exponentially flat) landscapes. Also introduces the simpler qBroyden variant.

9. **Kolotouros and Wallden [9].** QNG needs $\mathcal O(m^2)$ state preparations for $m$ parameters; Random Natural Gradient (RNG) uses random measurements and the classical Fisher information matrix instead of the quantum Fisher information, reducing this to $\mathcal O(m)$ (a quadratic “speed-up”) while matching QNG accuracy in numerical simulations. A second method, Stochastic-Coordinate QNG, optimizes only a randomly sampled subset of parameters and also saves resources.

10. **Haug and Kim [10].** Uses the QFIM
    $$\mathcal F_{ij}(\theta)=4\left[\langle\partial_i\psi\mid\partial_j\psi\rangle-\langle\partial_i\psi\mid\psi\rangle\langle\psi\mid\partial_j\psi\rangle\right],$$
    and the Gaussian-kernel approximation
    $$K(\theta,\theta')=|\langle\psi(\theta)\mid\psi(\theta')\rangle|^2\approx \exp\!\left[-\frac14\Delta\theta^{T}\mathcal F(\theta)\Delta\theta\right],$$
    with infinitesimal form $K(\theta,\theta+d\mu)=1-\frac14 d\mu^T\mathcal F(\theta)d\mu$. Defines generalized quantum natural gradient
    $$G_\beta(\theta)=\mathcal F^{-\beta}(\theta)\nabla K_t(\theta),\qquad \beta\in[0,1],$$
    interpolating standard gradient ($\beta=0$) and QNG ($\beta=1$); $\beta=\tfrac12$ is stable without regularization while $\beta>\tfrac12$ needs regularization. The adaptive learning rate is $\alpha_1=2\sqrt{-\log K_t(\theta)}/\sqrt{G_\beta(\theta)^T\mathcal F(\theta)G_\beta(\theta)}$. Also proves that if fidelity between the initial and target states is bounded below, gradient variance has a qubit-number-independent lower bound, and identifies a VQA (projected variational quantum dynamics) satisfying this constraint and hence trainable free of barren plateaus.

11. **McClean et al. [11].** For a wide class of reasonable parameterized quantum circuits, the probability that the gradient along any reasonable direction is non-zero to a fixed precision is exponentially small in the number of qubits. This is linked to the 2-design character of random circuits, making random initialization unsuitable for hybrid algorithms beyond a few qubits.

12. **Cerezo et al. [12].** Assuming an alternating layered ansatz whose blocks form local 2-designs: defining the cost with global observables produces exponentially vanishing gradients (barren plateaus) even for shallow circuits; defining it with local observables yields at worst polynomially vanishing gradients so long as depth is $\mathcal O(\log n)$. Establishes a locality–trainability connection, with simulations up to 100 qubits for a quantum autoencoder.

13. **Wang et al. [13].** For local Pauli noise, proves that the gradient vanishes exponentially in the number of qubits $n$ if circuit depth grows linearly with $n$. These noise-induced barren plateaus are conceptually distinct from noise-free barren plateaus caused by random initialization. The result covers generic ansätze including the Quantum Alternating Operator Ansatz and Unitary Coupled Cluster, with numerical evidence for QAOA under a realistic hardware noise model.

14. **Cerezo et al. [14].** Review of VQAs as a leading NISQ strategy in which a classical optimizer trains a parametrized quantum circuit; surveys applications, trainability, accuracy, and efficiency challenges, mitigation strategies, and prospects for quantum advantage.

15. **Bharti et al. [15].** Review of NISQ computational paradigms and algorithms: devices have hundreds of noisy, non-error-corrected qubits with limited coherence; the review covers algorithmic structure, limitations, advantages, and benchmarking/software tools across physics, chemistry, optimization, and machine learning.

16. **Dunjko et al. [16].** Proposes a systematic quantum-information treatment of machine learning covering supervised, unsupervised, and reinforcement learning; notes that quantum improvements had been reported for supervised/unsupervised learning while RL had received much less attention. Foundational reference for quantum-enhanced RL.

17. **Meyer et al. [17].** Uses Lipschitz bounds from robust quantum machine learning to regularize a quantum policy-gradient method, RegQPG; reports improved robustness and generalization of learned policies. Also introduces a curriculum-learning variant intended to minimize training failures; validated numerically. Preprint only.

18. **Kaldari et al. [18] (added survey).** Surveys recent QRL advances, including algorithms, architectures, supporting SDKs, applications in quantum and classical domains, and open challenges. Preprint only; useful as a 2025 overview, not as a primary technical result.

19. **Sequeira et al. [19] (added primary/critical).** Analyzes quantum vs. classical FIM preconditioning using Löwner inequalities and finds that a PQC agent using the quantum FIM without additional insights typically incurs larger approximation error and is not guaranteed to beat the classical FIM. Empirically, quantum-FIM preconditioning beats standard gradient ascent but is generally not superior to classical-FIM preconditioning—an important caveat to QNPG claims in [2].

20. **Xu and Aggarwal [20] (added primary/theory).** Proposes a QNPG algorithm for model-free QRL with quantum oracle access to the MDP, replacing random sampling in natural policy-gradient estimators with deterministic truncated gradient estimation; the resulting bounded bias decays exponentially with truncation level. Proves sample complexity $\tilde{\mathcal O}(\epsilon^{-1.5})$ for quantum-oracle queries, improving on the classical lower-bound scaling $\tilde{\mathcal O}(\epsilon^{-2})$ for queries to the MDP.

## 3. Suggested citation map

| Manuscript use | Suggested citations | Why / note |
|---|---|---|
| Foundations of quantum-enhanced RL | [16], [3], [5], [18] | [16] foundational framework; [3] PQC policies; [5], [18] surveys |
| VQC policies and policy-gradient theorems | [3], [4], [6], [17], [20] | representation, approximation guarantees, trainability, regularization, sample complexity |
| QFIM/QNG geometry and update equations | [1], [7], [9], [10] | [1] QGT/FS metric and QNG; [7] noisy/mixed-state QNG; [9] classical-FIM alternative; [10] Gaussian kernel/GQNG |
| Quantum natural policy gradients | [2], [1], [19], [20] | [2] QNPG algorithm and QFIM approximation; [19] critical comparison with classical FIM; [20] theory/sample complexity |
| Second-order / preconditioned optimizers | [1], [2], [8], [9], [10] | block-diagonal QFIM, QNPG, Broyden updates, random measurements, adaptive GQNG |
| Barren plateaus and trainability | [11], [12], [13], [6], [10] | random-init, cost-locality, noise-induced, policy-specific, and fidelity-constrained trainability |
| Noise and NISQ constraints | [13], [7], [15], [14], [6] | noise-induced BPs, mixed-state QFI, hardware constraints, reviews |
| Surveys and positioning | [5], [14], [15], [18] | QRL, VQAs, NISQ algorithms, recent QRL advances |
| Mathematical optimization framework | [1], [2], [4], [7], [10], [19], [20] | objective/gradient definitions, metric geometry, regularized updates, approximation error, convergence/sample bounds |

## 4. Uncertain / not verified, and metadata corrections

- **#3 authors corrected.** The listed coauthors “Fiderer, Nautrup, Kübler” are not authors of the NeurIPS 2021 paper. They are authors of Jerbi et al., “Quantum machine learning beyond kernel methods,” *Nature Communications* **14**, 517 (2023). The verified NeurIPS authors are **Jerbi, Gyurik, Marshall, Briegel, Dunjko**.
- **#10 has no verified journal venue.** arXiv and INSPIRE show only arXiv:2104.14543v3 (2021). Cite it as a preprint, not as a journal article.
- **#5, #17, #18 are preprints by our check.** No journal reference/DOI was found on arXiv or INSPIRE for [5] (v2 2024), [17] (2024), or [18] (2025). Do not attach a peer-reviewed venue without further checking.
- **#7 spelling/year/ID.** Published title is “Quantum natural gradient generalized to noisy and nonunitary circuits” (PRA 2022); arXiv title uses “generalised … non-unitary” (v1 2019, v5 2022). Correct arXiv ID is **1912.08660**, not a 2021/2022 ID.
- **#8 title is abbreviated in the prompt.** Full title begins “Optimizing Variational Quantum Algorithms with qBang: …”; the rest is verified above.
- **#12 exact title.** “Cost Function Dependent Barren Plateaus in Shallow Parametrized Quantum Circuits” (not “variational”).
- **#15 exact title.** Includes “(NISQ)”: “Noisy intermediate-scale quantum (NISQ) algorithms.”
- **#4 and #6 venue corrected/confirmed.** [4] is *Quantum Machine Intelligence* **5**, 18 (2023), not merely “2023”; [6] is *Machine Learning: Science and Technology* **5**, 035037 (2024), not only arXiv.
- **#2 venue detail.** QCE 2023, vol. 2, pp. 36–41, QML@QCE 2023 workshop paper; DOI verified.
- **No independent proof/numerical audit.** Except for the explicit formulas quoted from arXiv HTML for [1], [2], and [10], claims are abstract-level and were not checked against every theorem, appendix, or code repository. Theory claims in [3], [10], [13], [19], [20] should be checked against the theorem statements before being used as formal premises.
- **Not included.** Other relevant 2024–2026 items appeared in searches (e.g., mixed-state/thermal QNG and additional QRL optimizer papers), but only the three additions above were verified in detail to stay within the requested limit.
