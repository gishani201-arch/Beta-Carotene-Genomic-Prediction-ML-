# LinkedIn Showcase Post

---

🚀 Proud to share my Major Project: **Machine Learning Framework for Ultra-High-Dimensional Genomic Prediction of Beta-Carotene Yield & Global Vitamin A Deficiency (VAD) Mitigation** 🧬🌾

Over 190 million preschool children suffer from **Vitamin A Deficiency (VAD)** worldwide, leading to preventable childhood blindness (**Xerophthalmia**) and severe immune vulnerability. Cassava (*Manihot esculenta*) is a vital caloric lifeline for 500+ million people, but natural white varieties contain virtually zero vitamin A. Breeding biofortified, $\beta$-carotene-rich orange varieties typically takes 12–24 months per field cycle.

Can we accurately predict root $\beta$-carotene yield at the seedling stage directly from DNA, while solving the extreme High-Dimensional Low-Sample-Size (HDLSS) genomic bottleneck?

### 🔬 The Technical Challenge
- **HDLSS Regime ($P \gg N$)**: 19,273 quality-filtered SNP markers across 18 chromosomes vs. only 93 clonal genotypes ($P/N \approx 207$).
- **The Epistasis Dilemma**: $\beta$-Carotene synthesis is a complex multi-enzyme cascade. Traditional quantitative genetics models (GBLUP) assume purely linear additive effects, completely ignoring non-linear gene-gene interactions. Yet computing all pairwise interactions explicitly causes combinatorial explosion ($>1.85 \times 10^8$ pairs)!
- **Kinship Data Leakage**: Standard random K-fold cross-validation splits clonal relatives across train and test sets, causing models to memorize pedigree relatedness rather than true causal alleles.

### 💡 Our Solution: EG-ATNet (Epistasis-Gated Attention Transformer Network)
We designed a novel deep neural architecture that incorporates:
1. **Low-Rank Factorized Epistasis**: Computes all 2nd-order pairwise gene interactions in linear time $O(d \cdot F)$ using $F=32$ latent factors—compressing 124,000+ interactions into just 16,000 parameters!
2. **Chromosomal Multi-Head Attention Transformer**: Tokens adjacent SNPs into chromosomal windows to capture long-range Linkage Disequilibrium (LD) and polygenic regulation.
3. **Dynamic Sparsity Gating & Regularization**: Adaptively fuses additive linear, epistatic, and transformer features.
4. **Leakage-Proof Clustered Family Cross-Validation**: Uses spectral clustering on the VanRaden Genomic Relationship Matrix (GRM) to ensure zero family leakage across folds.

### 📊 Key Results & Breakthroughs
- 🏆 **EG-ATNet** achieved an out-of-fold **Pearson $r = 0.4463 - 0.4642$** and **$R^2 = 0.1720 - 0.1959$**, outperforming the domain gold standard GBLUP ($R^2 = 0.0360$) by nearly **$5\times$ more explained genetic variance**!
- 🔬 **Ablation Insight**: Ablating the epistasis layer resulted in a **45.5% drop in $R^2$**, proving that non-linear gene interactions are the engine of carotenoid accumulation.
- 🧬 **Biomarker Discovery**: Genome-wide Manhattan plots pinpointed critical QTL clusters on Chromosomes 17 and 18 mapping adjacent to *CRTISO* (Carotenoid Isomerase) and *LCYB* (Lycopene $\beta$-cyclase).

### 🩺 Translating Plant Genomics to Human Health
We built a full-stack interactive **Streamlit Web Application** featuring an end-to-end **Disease Prevention Portal**:
- Converts predicted plant $\beta$-carotene ($\mu\text{g/g}$) into human **Retinol Activity Equivalents (RAE)**.
- Models Recommended Daily Allowance (RDA) fulfillment for vulnerable groups (preschool children, pregnant mothers).
- Classifies **WHO Xerophthalmia Risk Tiers** (Night Blindness XN, Bitot's Spots X1B, Keratomalacia X3) and generates clinical biofortification impact certificates!

Open-source data: Kenya Agricultural and Livestock Research Organisation (KALRO) on Zenodo (DOI: 10.5281/zenodo.21702898).

Huge thanks to my advisors, mentors, and the open-source genomics community! 

#MachineLearning #DeepLearning #Bioinformatics #GenomicSelection #ComputationalBiology #Biofortification #DataScience #PyTorch #Streamlit #GlobalHealth #AIInAgriculture
