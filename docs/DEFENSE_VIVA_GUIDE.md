# Panel Defense & Comprehensive Viva Voce Guide

**Project Title**: Machine Learning Framework for Ultra-High-Dimensional Genomic Prediction of $\beta$-Carotene Yield and Disease Risk Mitigation  
**Level**: Major Project Defense / Master's Thesis Oral Examination  
**Domain**: Bioinformatics, Machine Learning, Deep Genomics, Public Health Informatics  

---

## Question 1: What is the fundamental problem your major project solves?
**Answer**:  
Our project addresses two interconnected challenges:
1. **The Plant Genomics Problem**: Breeding biofortified crops with high provitamin A $\beta$-carotene takes 12–24 months per vegetative cycle using costly chemical chromatography. Genomic selection allows predicting yield directly from DNA markers at seedling stage, but faces an extreme **High-Dimensional Low-Sample-Size (HDLSS)** dilemma ($P = 19,273$ SNPs vs. $N = 93$ lines). Standard quantitative genetics (GBLUP) assumes purely additive linear effects and misses non-linear enzymatic epistasis, while standard deep neural networks overfit catastrophically.
2. **The Clinical Disease Problem**: Malnutrition causes **Vitamin A Deficiency (VAD)** and **Xerophthalmia (nutritional childhood blindness)** in >190 million children. No existing genomic selection framework connects plant genomic predictions to downstream human dietary bioconversion, Retinol Activity Equivalents (RAE), and disease eradication.

Our framework introduces **EG-ATNet**, a novel low-rank factorized epistasis and attention transformer network that outperforms GBLUP by **+125% in Pearson accuracy ($r = 0.4463 - 0.4642$)**, paired with an interactive **Disease Prevention Portal** evaluating clinical RDA coverage.

---

## Question 2: What is the High-Dimensional Low-Sample-Size (HDLSS) dilemma, and why can't we just use a standard ResNet or Multi-Layer Perceptron (MLP)?
**Answer**:  
In HDLSS regimes, $P \gg N$ ($19,273 \gg 93$, with $P/N \approx 207$).
- A standard MLP would require an input layer of size $19,273 \times H$. Even with a small hidden dimension $H=64$, the first layer alone has over **1.23 million parameters**, which will instantly memorize $N=93$ sample points, producing zero training loss but completely random generalization ($R^2 < 0$).
- Standard Convolutional Neural Networks (CNNs/ResNets) assume 2D spatial locality and translation invariance (e.g., adjacent pixels in an image). However, SNP markers in a flat vector do not share continuous 2D spatial invariance, and pooling layers destroy discrete single-locus allelic signals.
- **Our Solution**: EG-ATNet uses **fold-safe biological prescreening** to focus on $K=500$ prioritized markers, uses **low-rank matrix factorization** ($F=32$ factors) to capture interactions in linear time, tokenizes markers into chromosomal chunks for self-attention, and enforces severe $L_1$ and weight decay regularization.

---

## Question 3: How is the VanRaden (2008) Genomic Relationship Matrix (GRM) mathematically constructed?
**Answer**:  
The VanRaden Method 1 Genomic Relationship Matrix $G \in \mathbb{R}^{N \times N}$ is formulated as:
$$G = \frac{(M - P)(M - P)^T}{2 \sum_{j=1}^P p_j (1 - p_j)}$$
Where:
- $M \in \{0, 1, 2\}^{N \times P}$ is the allele dosage matrix (0 = homozygous major, 1 = heterozygous, 2 = homozygous minor).
- $P$ is a matrix where column $j$ contains $2 p_j$, with $p_j$ being the minor allele frequency (MAF) of locus $j$.
- $(M - P)$ centers the genotypes around their population mean allele frequencies.
- The denominator $2 \sum p_j (1 - p_j)$ is the binomial variance across all polymorphic loci, scaling the matrix so that diagonal elements represent individual inbreeding coefficients ($G_{ii} \approx 1 + F_i$) and off-diagonal elements reflect realized Identity-By-Descent (IBD) kinship between pairs of lines.

---

## Question 4: Why does standard Random K-Fold Cross-Validation fail in genomic breeding? What is Clustered Family Cross-Validation?
**Answer**:  
- **The Failure of Random K-Fold**: In crop breeding populations, many lines are full-sibs, half-sibs, or clonal derivatives sharing identical chromosome segments. When you split randomly, related family members end up in both the training set and the test set. The model merely **memorizes pedigree kinship** rather than discovering true causal marker effects. This produces an illusion of high accuracy, but when the model is tested on a truly un-related new variety in the field, accuracy collapses to zero or negative $R^2$.
- **Our Clustered Family CV**: We perform spectral decomposition (PCA) on the VanRaden GRM, cluster samples into genetic sub-families, and use **greedy bin-packing** to assemble 5 balanced folds. Entire genetic families are assigned strictly to either training or testing. This guarantees **zero kinship data leakage**.

---

## Question 5: How does your low-rank factorized epistasis layer work mathematically? How does it bypass the $O(P^2)$ combinatorial explosion?
**Answer**:  
Explicitly computing all pairwise 2nd-order epistatic interactions between $d$ markers requires:
$$\text{Interaction}(x) = \sum_{i=1}^d \sum_{j=i+1}^d x_i x_j w_{ij}$$
For $d=19,273$, this is $\frac{19,273 \times 19,272}{2} \approx 1.85 \times 10^8$ features, which is computationally intractable and leads to extreme overfitting.
Even for $d=500$, there are $124,750$ explicit pairs.

**Our Factorization**: We project the interaction weights into a low-rank latent factor space of rank $F=32$:
$$\langle v_i, v_j \rangle = \sum_{f=1}^F v_{i,f} v_{j,f}$$
Using the algebraic identity:
$$\sum_{i=1}^d \sum_{j=i+1}^d x_i x_j \langle v_i, v_j \rangle = \frac{1}{2} \sum_{f=1}^F \left[ \left(\sum_{j=1}^d x_j v_{j,f}\right)^2 - \sum_{j=1}^d x_j^2 v_{j,f}^2 \right]$$
Now, computing this takes **$O(d \cdot F)$ linear time**! For $d=500$ and $F=32$, it requires only $16,000$ operations instead of $124,750$ explicit parameters, allowing EG-ATNet to model non-linear epistasis without combinatorial explosion.

---

## Question 6: Why did you use a Transformer / Multi-Head Self-Attention module for genomic SNPs? How are the tokens constructed?
**Answer**:  
In genomes, alleles do not act in isolation; they are inherited in correlated chromosomal blocks due to **Linkage Disequilibrium (LD)** and physical proximity on the chromosome.
- Rather than feeding 500 individual scalars into a transformer (which would require $500 \times 500$ attention maps), we order the SNPs along their physical chromosomal positions and chunk them into **$T = 25$ sequential genomic tokens**, each containing $C = 20$ adjacent SNPs.
- A linear projection converts each 20-SNP chunk into a $D=32$ embedding vector.
- The Multi-Head Attention ($h=4$ heads) computes queries, keys, and values across these 25 chromosomal window tokens:
  $$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$
- This allows the network to learn which distant chromosomal regions are co-regulated or epistatically linked across the cassava genome.

---

## Question 7: What is the biological function of $\beta$-carotene in crops, and what specific genes regulate its biosynthesis?
**Answer**:  
$\beta$-Carotene is a tetraterpenoid ($C_{40}H_{56}$) carotenoid that functions as an accessory light-harvesting pigment and antioxidant in plants, and the primary provitamin A precursor in human diets.
The core biosynthetic pathway consists of:
1. **Geranylgeranyl diphosphate (GGPP)** $\to$ condensation by **Phytoene Synthase (*PSY*)** to produce phytoene (the rate-limiting commitment step). In cassava, *MePSY2* on Chromosome 1 is the master regulator.
2. Desaturation and isomerization by *PDS*, *ZDS*, and **Carotenoid Isomerase (*CRTISO*)** to yield all-trans-lycopene.
3. Cyclization of lycopene by **Lycopene $\beta$-Cyclase (*LCYB*)** to form $\beta$-carotene (introducing two $\beta$-ionone rings).
Our genome-wide Manhattan plot identified peak biomarker SNPs on **Chromosome 18** and **Chromosome 17** that directly map adjacent to *CRTISO* and *LCYB*.

---

## Question 8: What is the connection between $\beta$-carotene and human disease? What is Xerophthalmia, and what are the WHO clinical stages?
**Answer**:  
When consumed, $\beta$-carotene is enzymatically cleaved by **$\beta$-carotene oxygenase 1 (BCO1)** in human intestinal enterocytes into two molecules of retinal, which are reduced to **retinol (active Vitamin A)**.
Vitamin A is the essential cofactor for **rhodopsin** (the photoreceptor pigment in retinal rod cells) and is required for maintaining mucosal and corneal epithelial integrity.

**Xerophthalmia** is the spectrum of ocular manifestations of Vitamin A Deficiency:
- **Stage XN**: Night Blindness (Nyctalopia) — loss of visual adaptation in dim light due to rhodopsin depletion.
- **Stage X1A**: Conjunctival Xerosis — dryness and loss of luster in the conjunctiva.
- **Stage X1B**: Bitot's Spots — foamy, triangular, keratinized plaques on the bulbar conjunctiva.
- **Stage X2**: Corneal Xerosis — corneal haze and lack of wetting.
- **Stage X3A/X3B**: Corneal Ulceration / Keratomalacia — liquefactive stromal necrosis causing irreversible blindness.
- **Stage XS**: Corneal Scarring — permanent visual impairment.

Our platform calculates whether the predicted $\beta$-carotene yield covers $\ge 100\%$ of RDA, completely mitigating Stages XN through X3.

---

## Question 9: How did you convert predicted crop $\beta$-carotene yield ($\mu\text{g/g}$) into human clinical Retinol Activity Equivalents (RAE)?
**Answer**:  
We implemented the WHO/FAO and Institute of Medicine (IOM) nutritional conversion model:
$$\text{Daily RAE } (\mu\text{g}) = \frac{\hat{y} \cdot M_{\text{consumption}} \cdot R_{\text{retention}}}{\kappa}$$
Where:
- $\hat{y}$ = Predicted $\beta$-carotene yield in $\mu\text{g/g}$ dry weight.
- $M_{\text{consumption}}$ = Daily intake in grams dry root equivalent (typically 150g–250g for children, 250g–350g for adults).
- $R_{\text{retention}}$ = Post-harvest cooking and processing retention factor ($0.75$, i.e., $75\%$ preserved after boiling/drying).
- $\kappa$ = Bioconversion ratio. According to WHO standards, $\kappa = 12$, meaning **$12\,\mu\text{g}$ of dietary $\beta$-carotene yields $1\,\mu\text{g}$ of bioactive Retinol Activity Equivalent (RAE)**.

The daily RAE is then divided by the age-specific Recommended Daily Allowance (e.g., $300\,\mu\text{g/day}$ for preschool children) to determine % RDA coverage.

---

## Question 10: What dataset did you use? What were the filtering and preprocessing criteria?
**Answer**:  
- **Dataset**: Real open-access trial from the Kenya Agricultural and Livestock Research Organisation (KALRO), hosted on Zenodo (DOI: `10.5281/zenodo.21702898`).
- **Samples**: $N = 93$ clonal lines.
- **Raw Genotypes**: 58,649 DArTseq SNP markers in HapMap format.
- **Quality Control (QC)**:
  1. Converted IUPAC nucleotide codes to minor allele dosage $\{0, 1, 2\}$.
  2. Filtered out markers with **Call Rate $< 80\%$** (high missingness).
  3. Filtered out markers with **Minor Allele Frequency (MAF) $< 0.05$** (near-monomorphic noise).
  4. Imputed remaining missing values with locus-specific mean allele dosage ($2 p_j$).
  - **Final Output**: $P = 19,273$ high-confidence polymorphic SNPs.

---

## Question 11: How does your novel architecture (EG-ATNet) compare against GBLUP and modern tree ensembles like XGBoost and LightGBM?
**Answer**:  
Across 5-fold Clustered Family Cross-Validation:
- **EG-ATNet**: Out-of-fold **$R^2 = 0.1720 - 0.1959$**, **Pearson $r = 0.4463 - 0.4642$**, RMSE = $1.66\,\mu\text{g/g}$.
- **XGBoost**: $R^2 = 0.1010$, Pearson $r = 0.3520$.
- **Ridge Regression**: $R^2 = 0.0885$, Pearson $r = 0.3230$.
- **GBLUP (Domain Standard)**: $R^2 = 0.0360$, Pearson $r = 0.1979$.
- **Random Forest**: $R^2 = 0.0046$, Pearson $r = 0.1937$.

EG-ATNet outperforms GBLUP by **+125% in Pearson $r$** and explains **nearly $5\times$ more phenotypic variance ($R^2$)**. It beats tree ensembles because decision trees create axis-aligned step functions that struggle with dense, polygenic additive background variance, whereas EG-ATNet explicitly models additive, epistatic, and contextual features in three dedicated branches.

---

## Question 12: What did your ablation experiments prove regarding the relative importance of epistasis vs. self-attention?
**Answer**:  
Our systematic ablations ($N=93, K=500$) showed:
1. **Full EG-ATNet**: $R^2 = 0.1959$, Pearson $r = 0.4642$.
2. **Without Epistasis (Linear + Attention)**: $R^2$ collapsed to **$0.1068$ (a 45.5% drop)**.
3. **Without Attention (Linear + Epistasis)**: $R^2$ decreased to **$0.1460$ (a 25.5% drop)**.

**Conclusion**: While both modules are critical, **factorized epistasis is the single most dominant non-linear contributor**, mathematically verifying our biological hypothesis that enzymatic interactions along the carotenoid pathway drive $\beta$-carotene yield.

---

## Question 13: How did you select the optimal feature dimension ($K=500$)? What happens when $K=100$ or $K=1000$?
**Answer**:  
We evaluated marker dimensions $K \in [100, 250, 500, 1000]$:
- At **$K = 100$**: $R^2 = 0.0508$ (underfitting; 100 markers are insufficient to capture secondary modifier QTLs and multi-locus epistasis).
- At **$K = 250$**: $R^2 = 0.1008$.
- At **$K = 500$**: $R^2 = 0.1959$ (optimal balance).
- At **$K = 1000$**: $R^2 = 0.1315$ (overfitting; in a sample of $N=93$, adding 500 more markers introduces more statistical noise than signal).
Thus, $K=500$ represents the optimal bias-variance trade-off in this HDLSS regime.

---

## Question 14: What are the identified top biomarker SNPs and where do they map in the cassava genome?
**Answer**:  
Using $-\log_{10}(p)$ association scores, the top candidate SNPs include:
- `7121822|F|0-8:G>A` on **Chromosome 18** (pos: 3.93 Mb, $-\log_{10} p = 4.64$).
- `7123473|F|0-6:T>C` on **Chromosome 17** (pos: 33.04 Mb, $-\log_{10} p = 3.94$).
- `13855778|F|0-29:T>C` on **Chromosome 10** (pos: 9.69 Mb, $-\log_{10} p = 3.93$).
- `7117258|F|0-47:G>A` on **Chromosome 18** (pos: 3.96 Mb, $-\log_{10} p = 3.85$).

These markers map adjacent to *CRTISO* (Carotenoid Isomerase) and *LCYB* (Lycopene $\beta$-cyclase), two core enzymatic checkpoints governing $\beta$-carotene flux.

---

## Question 15: If the dataset has only $N=93$ samples, how can you be sure the model is not overfitting?
**Answer**:  
We instituted four strict scientific safeguards:
1. **Out-of-Fold Evaluation**: All reported metrics ($R^2 = 0.1720$, Pearson $r = 0.4463$) are calculated strictly on **unseen out-of-fold validation sets**, not training data.
2. **Leakage-Free Clustered CV**: Folds are split by genetic family clusters, preventing pedigree memorization.
3. **Strict In-Fold Feature Prescreening**: Univariate feature selection is performed inside each fold's training split, with zero knowledge of the validation fold.
4. **Heavy Regularization**: EG-ATNet utilizes low factor rank ($F=32$), dropout ($p=0.3$), $L_1$ sparsity penalty ($\lambda_1 = 10^{-4}$), weight decay ($10^{-3}$), and gradient clipping ($1.0$).
The consistent performance across multiple folds and the alignment of top markers with known biosynthetic genes confirms genuine biological generalization.

---

## Question 16: What is the practical real-world impact of the Streamlit web dashboard?
**Answer**:  
The dashboard (`app/app.py`) serves two distinct communities:
1. **Plant Breeders**: Can upload or select newly sequenced seedling clones, obtain real-time $\beta$-carotene yield predictions ($\mu\text{g/g}$) with 95% confidence intervals, and inspect biomarker alleles without waiting 18 months for root harvest.
2. **Public Health Nutritionists & Ag-Extension Workers**: Can input local consumption habits and target demographics (e.g., preschool children or pregnant mothers) to determine whether an elite biofortified variety will satisfy nutritional RDA requirements and certify the eradication of Xerophthalmia and Vitamin A Deficiency in target communities.
