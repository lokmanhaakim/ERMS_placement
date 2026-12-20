# 4.4.3 Trajectory Clustering

Sections 4.4.1 and 4.4.2 established that trajectory geometry was generally reproducible across the three meteorological inputs and that transport opportunities towards Malaysia were concentrated among the Chinese NPPs during specific periods. Trajectory clustering was subsequently applied to determine whether these individual events formed recurring and physically interpretable airflow regimes. This distinction is important because a large archive of trajectories can contain several geometrically different pathways even when their final compass directions are similar. Clustering reduces that archive into representative mean pathways while retaining information on occurrence, receptor relevance, and persistence.

The conceptual framework followed Hernández-Ceballos et al. (2020), who first identified recurring airflow patterns using HYSPLIT trajectories and then used persistent airflow days to select conditions for dispersion and ground-deposition assessment. The present study extended that approach to six transboundary NPP sources and a receptor-country application. Each NPP was analysed independently for 2022, 2023, and 2024, producing 18 annual clustering experiments. Receptor relevance was evaluated after the clusters had been formed and therefore did not influence cluster membership.

## HYSPLIT clustering procedure

ERA5/legacy ECMG was retained as the reference trajectory archive for the clustering analysis. Meteorological-input sensitivity had already been evaluated independently in Section 4.4.1. Combining ERA5, GDAS, and NCEP trajectories within one clustering run would have represented the same launch time up to three times and introduced unequal weighting on dates with a missing meteorological product. The annual ERA5 clusters were therefore interpreted together with, rather than as a replacement for, the three-dataset sensitivity results.

The official HYSPLIT Standard clustering workflow was executed using `cluster.exe` and `cluslist.exe`. No Python clustering approximation, K-means substitution, or fallback algorithm was used. The official HYSPLIT procedure begins with each trajectory assigned to its own cluster. At each iteration, every possible cluster pair is evaluated and the pair producing the smallest increase in total spatial variance is merged. NOAA defines the spatial variance for trajectory \(j\) in cluster \(i\) as the sum of the squared distances between each trajectory endpoint and the corresponding endpoint of its cluster-mean trajectory (NOAA Air Resources Laboratory, 2025):

\[
SV_{i,j}=\sum_{k=1}^{m}\left\lVert P_{j,k}-M_{i,k}\right\rVert^2,
\]

where \(P_{j,k}\) is endpoint \(k\) of trajectory \(j\), \(M_{i,k}\) is the corresponding endpoint of the mean trajectory for cluster \(i\), and \(m\) is the number of aligned endpoints. Cluster spatial variance and total spatial variance were then

\[
CSV_i=\sum_{j=1}^{n_i}SV_{i,j},
\]

and

\[
TSV=\sum_{i=1}^{K}CSV_i.
\]

The iterative merging continues until one cluster remains. A sharp increase in the percentage change of TSV indicates that geometrically dissimilar groups are beginning to be combined; consequently, the solution immediately before that increase is retained. The percentage change was read from the official HYSPLIT `DELPCT` output. A 30% break criterion was applied initially, followed by the documented 20% option if no 30% candidate was available. To preserve interpretability and maintain a common upper bound among NPP-years, the selected solution was limited to a maximum of eight clusters. When an earlier `DELPCT` candidate exceeded eight clusters, the next documented break with \(K\leq8\) was selected. This maximum-cluster rule constrained the presentation but did not replace the official TSV-based merging procedure.

Only trajectories having the modal full endpoint length within each annual archive were included because official HYSPLIT clustering compares corresponding endpoints and requires compatible trajectory durations. Most annual archives were represented by 120-h trajectories. Fangchenggang had a modal duration of 118 h and was clustered at that observed common duration rather than being artificially extended. Between 528 and 696 full-length trajectories were retained per NPP-year. Short trajectories were excluded before clustering.

Cluster identifiers are local to each annual analysis. Thus, Fuqing Cluster 1 in 2022 is not assumed to represent the same atmospheric regime as Fuqing Cluster 1 in 2023. Interannual interpretation was instead based on physical characteristics, including mean-path direction, trajectory extent, occurrence, receptor specificity, and persistence.

## Cluster occurrence, receptor specificity, and persistence

For cluster \(C_k\), its occurrence frequency was calculated as

\[
P(C_k)=\frac{N_k}{N}\times100\%,
\]

where \(N_k\) is the number of trajectories assigned to cluster \(k\) and \(N\) is the total number of retained full-length trajectories. Malaysia relevance within a cluster was

\[
P(MY\mid C_k)=\frac{N_{\mathrm{Reach},k}+N_{\mathrm{Probable},k}}
{N_k}\times100\%,
\]

and the contribution of that cluster to all relevant trajectories in the same NPP-year was

\[
Contribution_k=\frac{N_{MY,k}}
{\sum_{r=1}^{K}N_{MY,r}}\times100\%.
\]

These quantities describe different properties. \(P(C_k)\) measures how frequently an airflow pattern occurred, whereas \(P(MY\mid C_k)\) measures how specifically that pattern was associated with transport towards Malaysia. A relatively small cluster may therefore be more important for receptor-oriented preparedness than the largest annual cluster.

The archived post-cluster relevance audit used the parameters recorded when the clustering analysis was generated: a 100-km core distance buffer, a 10° angular tolerance around the receptor sector, and a 300-km endpoint-approach tolerance. The 300-km condition was accepted only when the endpoint-tail direction was aligned with Malaysia and the trajectory was still approaching the receptor. These settings affect only the post-cluster relevance labels and do not affect the HYSPLIT cluster membership. Since Section 4.4.2 used a separately standardised ensemble screen, absolute relevance percentages from the two sections should not be combined arithmetically. Their source ranking, seasonality, direction, and recurrence can nevertheless be compared qualitatively.

A persistent airflow day followed the definition adopted by Hernández-Ceballos et al. (2020): both the 00:00 and 12:00 UTC trajectories on the same date had to belong to the same cluster. This study additionally defined a **persistent Malaysia-relevant day** as a persistent day on which both trajectories satisfied the cluster-analysis receptor criterion. The distinction separates a stable airflow regime from a stable airflow regime specifically oriented towards Malaysia.

## Annual clustering outcomes

The selected annual solutions contained four to eight clusters (Table 4.4.11). This variation indicates that one fixed number of representative pathways was not suitable for every source and year. A larger optimum cluster number does not by itself indicate greater transport risk; it means that more pathway geometries remained distinguishable before the selected `DELPCT` break.

**Table 4.4.11. Annual official-HYSPLIT trajectory clustering, Malaysia-relevance, and persistence results. Relevant percentages use retained full-length trajectories as the denominator. Persistent days require the 00:00 and 12:00 UTC trajectories to occur in the same annual cluster.**

| NPP | Year | Full-length trajectories | Selected clusters | Relevant trajectories (%) | Complete 00/12 days | Persistent days | Persistent relevant days |
|---|---:|---:|---:|---:|---:|---:|---:|
| Changjiang | 2022 | 568 | 7 | 14.6 | 245 | 158 | 20 |
| Changjiang | 2023 | 610 | 8 | 7.4 | 274 | 157 | 11 |
| Changjiang | 2024 | 549 | 6 | 9.3 | 233 | 151 | 12 |
| Fangchenggang | 2022 | 565 | 4 | 8.3 | 240 | 183 | 14 |
| Fangchenggang | 2023 | 528 | 8 | 4.2 | 226 | 123 | 2 |
| Fangchenggang | 2024 | 537 | 6 | 4.5 | 223 | 135 | 4 |
| Fuqing | 2022 | 604 | 6 | **18.5** | 269 | 166 | **23** |
| Fuqing | 2023 | 597 | 7 | **15.2** | 263 | 142 | **20** |
| Fuqing | 2024 | 593 | 4 | **13.5** | 259 | 183 | **27** |
| Kudankulam | 2022 | 696 | 7 | 0.3 | 337 | 239 | 0 |
| Kudankulam | 2023 | 679 | 5 | 0.1 | 326 | 250 | 0 |
| Kudankulam | 2024 | 677 | 8 | 0.3 | 324 | 237 | 0 |
| Ling Ao | 2022 | 566 | 8 | **12.5** | 249 | 159 | 14 |
| Ling Ao | 2023 | 612 | 7 | **9.2** | 276 | 144 | 16 |
| Ling Ao | 2024 | 575 | 4 | **10.4** | 247 | 186 | 16 |
| Madras | 2022 | 671 | 4 | 0.0 | 317 | 262 | 0 |
| Madras | 2023 | 676 | 7 | 0.0 | 321 | 218 | 0 |
| Madras | 2024 | 662 | 6 | 0.3 | 312 | 242 | 0 |

Fuqing produced the highest Malaysia-relevant fraction in every year: 18.5% in 2022, 15.2% in 2023, and 13.5% in 2024. Ling Ao ranked second, with 12.5%, 9.2%, and 10.4%, respectively. Changjiang ranked third and Fangchenggang fourth. The independently clustered annual archives therefore reproduced the source hierarchy found in Section 4.4.2. More importantly, the relevant trajectories were organised within recurring southward and southwesterly clusters rather than appearing only as isolated paths.

Kudankulam and Madras exhibited a different pattern. They recorded between 218 and 262 persistent airflow days in several years, but neither source produced a persistent Malaysia-relevant day. Thus, persistence alone was not evidence of Malaysian exposure potential. It had to be combined with receptor alignment and pathway extent.

**Figure 4.4.7. Summary diagnostics for 18 annual official-HYSPLIT clustering analyses. Heatmaps show (a) the selected number of clusters, (b) the percentage of full-length trajectories classified as Malaysia-relevant, (c) the number of persistent airflow days, and (d) the number of persistent Malaysia-relevant days for each NPP and year. Separate colour scales are used because panels represent different units. Cluster-relevance values use the archived post-cluster screening criterion and are not radiological-impact probabilities.**

## Seasonal representation of annual clusters

Annual cluster memberships were divided according to the four study seasons after clustering. The trajectories were not reclustered by season. Therefore, an entry such as “5/2” means that five clusters from the annual solution were represented during the season and two of those clusters contained at least one Malaysia-relevant trajectory. It is not a new season-specific optimum of five clusters.

**Table 4.4.12. Seasonal representation of annual HYSPLIT clusters, reported as active annual clusters/clusters containing at least one Malaysia-relevant trajectory.**

| NPP-year | NEM | IM1 | SWM | IM2 |
|---|---:|---:|---:|---:|
| Changjiang 2022 | 7/3 | 7/2 | 7/0 | 5/2 |
| Changjiang 2023 | 8/3 | 6/0 | 6/0 | 7/2 |
| Changjiang 2024 | 6/2 | 5/0 | 6/0 | 5/2 |
| Fangchenggang 2022 | 4/2 | 4/0 | 4/0 | 4/1 |
| Fangchenggang 2023 | 8/3 | 7/0 | 8/0 | 7/2 |
| Fangchenggang 2024 | 6/2 | 5/0 | 6/0 | 4/2 |
| Fuqing 2022 | **5/2** | 6/2 | 5/0 | 6/2 |
| Fuqing 2023 | **7/5** | 5/0 | 4/0 | 5/2 |
| Fuqing 2024 | **4/2** | 3/0 | 3/0 | 4/2 |
| Kudankulam 2022 | 6/0 | 4/0 | 4/0 | 6/1 |
| Kudankulam 2023 | 4/1 | 5/0 | 3/0 | 4/0 |
| Kudankulam 2024 | 5/1 | 5/0 | 5/1 | 5/0 |
| Ling Ao 2022 | 8/2 | 7/1 | 7/0 | 8/3 |
| Ling Ao 2023 | 7/3 | 5/0 | 5/0 | 7/1 |
| Ling Ao 2024 | 4/2 | 4/0 | 4/0 | 3/1 |
| Madras 2022 | 4/0 | 3/0 | 2/0 | 4/0 |
| Madras 2023 | 6/0 | 6/0 | 6/0 | 5/0 |
| Madras 2024 | 5/1 | 4/0 | 3/0 | 5/0 |

For example, Fuqing NEM 2022 contained members from five of the six annual clusters, of which C1 and C4 contained Malaysia-relevant trajectories. Fuqing NEM 2023 contained seven active annual clusters and five relevant clusters, while NEM 2024 contained four active and two relevant clusters. The larger number of relevant clusters in 2023 did not produce the highest annual relevant percentage; it indicates that the relevant pathways were distributed among more geometrically distinct groups. In 2022 and 2024, the same transport opportunity was more concentrated within a smaller number of principal clusters.

All four Chinese NPPs retained multiple active clusters during SWM, but none of those clusters contained a Malaysia-relevant trajectory. This result strengthens the Section 4.4.2 interpretation: zero SWM relevance was not caused by an absence of airflow diversity. Rather, the active summer-monsoon clusters were geometrically oriented away from the Malaysia-directed corridor.

**Figure 4.4.8. Seasonal representation of the annual HYSPLIT clusters. Panel (a) shows the number of clusters from each annual solution that were active during NEM, IM1, SWM, and IM2. Panel (b) shows the subset containing at least one Malaysia-relevant trajectory. Annual memberships were partitioned by season without reclustering; consequently, the cell values are counts of annual cluster IDs represented within a season, not season-specific optimum cluster numbers.**

## Principal Malaysia-relevant airflow clusters

Table 4.4.13 presents clusters contributing at least 10% of the relevant trajectories within their NPP-year. Two characteristic forms of receptor-relevant cluster were identified. The first was a broad SW cluster with moderate receptor specificity but high occurrence. The second was a smaller S or SSW cluster with lower overall occurrence but very high receptor specificity.

**Table 4.4.13. Principal annual clusters contributing at least 10% of the Malaysia-relevant trajectory set. Occurrence is relative to all full-length trajectories in the NPP-year; within-cluster relevance is \(P(MY\mid C_k)\); contribution is relative to all relevant trajectories in the same NPP-year.**

| NPP-year | Cluster | Occurrence (%) | Direction (TO) | Relevant within cluster (%) | Contribution to relevant set (%) | Persistent relevant days |
|---|---:|---:|---|---:|---:|---:|
| Changjiang 2022 | C1 | 15.5 | SW | 29.5 | 31.3 | 4 |
| Changjiang 2022 | C3 | 15.3 | SSW | **64.4** | **67.5** | **16** |
| Changjiang 2023 | C1 | 12.0 | SW | **50.7** | **82.2** | **10** |
| Changjiang 2024 | C2 | 31.3 | SW | 27.3 | **92.2** | **11** |
| Fangchenggang 2022 | C1 | 34.7 | SW | 23.5 | **97.9** | **14** |
| Fangchenggang 2023 | C1 | 14.6 | SW | 19.5 | 68.2 | 2 |
| Fangchenggang 2023 | C2 | 22.7 | SW | 5.0 | 27.3 | 0 |
| Fangchenggang 2024 | C4 | 17.3 | WSW | 18.3 | 70.8 | 2 |
| Fangchenggang 2024 | C5 | 20.1 | SW | 6.5 | 29.2 | 2 |
| Fuqing 2022 | C1 | 25.3 | SW | 37.9 | 51.8 | 9 |
| Fuqing 2022 | C4 | 9.3 | SSW | **96.4** | 48.2 | **14** |
| Fuqing 2023 | C1 | 6.2 | SSW | **100.0** | 40.7 | **10** |
| Fuqing 2023 | C2 | 18.9 | SW | 41.6 | 51.6 | **10** |
| Fuqing 2024 | C2 | 19.4 | WSW | 7.8 | 11.3 | 2 |
| Fuqing 2024 | C3 | 26.0 | SW | **46.1** | **88.8** | **25** |
| Ling Ao 2022 | C1 | 17.3 | SW | 38.8 | 53.5 | 4 |
| Ling Ao 2022 | C7 | 5.8 | S | **97.0** | 45.1 | **10** |
| Ling Ao 2023 | C2 | 13.2 | SW | **63.0** | **91.1** | **15** |
| Ling Ao 2024 | C1 | 30.1 | SW | 34.1 | **98.3** | **16** |

Fuqing illustrates why occurrence and receptor specificity must be reported separately. Its 2022 C1 cluster contained 25.3% of all complete trajectories and contributed 51.8% of the relevant set, but only 37.9% of its members were relevant. In contrast, C4 represented only 9.3% of all trajectories, yet 96.4% of its members were relevant to Malaysia. Similarly, Fuqing 2023 C1 and Ling Ao 2022 C7 had within-cluster relevance values of 100.0% and 97.0%, respectively. Selecting only the largest cluster would therefore omit small but highly diagnostic receptor-oriented regimes.

Changjiang changed from two principal relevant pathways in 2022 to one dominant pathway in 2023 and 2024. The 2022 SSW C3 cluster contributed 67.5% of relevant trajectories and generated 16 persistent relevant days. The 2023 SW C1 and 2024 SW C2 clusters contributed 82.2% and 92.2%, respectively. This indicates increasing concentration of the relevant annual set within one representative pathway, although it does not imply an increase in absolute risk.

Fangchenggang produced the weakest persistent clustering signal among the four Chinese sources. Its 2022 SW C1 cluster contributed 97.9% of relevant trajectories and generated 14 persistent relevant days. In 2023 and 2024 the relevant trajectories were divided between two clusters, with only two and four persistent relevant days. The Malaysia-directed Fangchenggang pathway was therefore less recurrent than the corresponding Fuqing and Ling Ao regimes.

Fuqing showed the strongest and most persistent atmospheric connection. Its relevant trajectories were organised into interpretable SW and SSW clusters in all three years. Fuqing C3 in 2024 contained 71 relevant trajectories, contributed 88.8% of the annual relevant set, and generated 25 persistent relevant days. Across 2022–2024, Fuqing produced 70 persistent relevant days, followed by Ling Ao with 46, Changjiang with 43, and Fangchenggang with 20.

Ling Ao also retained a stable southward signature. A small but highly receptor-specific southerly cluster occurred in 2022, while single SW clusters accounted for 91.1% and 98.3% of the relevant trajectories in 2023 and 2024. Recurrence of S–SSW–SW mean pathways across independently clustered years supports their interpretation as representative transport regimes rather than isolated trajectory anomalies.

**Figure 4.4.9. Official-HYSPLIT representative airflow clusters for the six NPPs in 2022. Individual trajectories are shown using cluster-specific colours, and the thicker line is the mean trajectory for each cluster. NPP locations and the Malaysian map outline provide source–receptor context. Cluster numbers are local to the 2022 NPP-specific solution and should not be matched numerically to other years.**

**Figure 4.4.10. Official-HYSPLIT representative airflow clusters for the six NPPs in 2023. Plotting conventions follow Figure 4.4.9. Differences in cluster number and geometry represent the annual TSV solution and interannual airflow variability; identical numerical labels do not imply identical regimes between years.**

**Figure 4.4.11. Official-HYSPLIT representative airflow clusters for the six NPPs in 2024. Plotting conventions follow Figure 4.4.9. The dominant Malaysia-relevant Fuqing and Ling Ao pathways remain concentrated in southward to southwestward mean trajectories.**

**Figure 4.4.12. Cluster occurrence and receptor specificity for Fuqing during 2022–2024. For each annual solution, bars show cluster occurrence among all retained trajectories and the percentage of members classified as Malaysia-relevant; the overlaid markers show contribution to the annual relevant set. This figure demonstrates that the most frequently occurring cluster is not necessarily the most receptor-specific cluster.**

## Seasonal composition of relevant clusters

When relevant cluster members were pooled over the three years, NEM accounted for 61.5% of Changjiang, 64.5% of Fangchenggang, 83.4% of Fuqing, and 75.9% of Ling Ao relevant trajectories. IM2 was the second-largest contributor, particularly for Changjiang and Fangchenggang. No relevant trajectory from the four Chinese NPPs occurred during SWM.

**Table 4.4.14. Seasonal percentage composition of the Malaysia-relevant trajectories assigned to the annual clusters, pooled over 2022–2024. Each NPP row sums to approximately 100%, subject to rounding.**

| NPP | NEM (%) | IM1 (%) | SWM (%) | IM2 (%) |
|---|---:|---:|---:|---:|
| Changjiang | 61.5 | 5.0 | 0.0 | 33.5 |
| Fangchenggang | 64.5 | 0.0 | 0.0 | 35.5 |
| Fuqing | 83.4 | 3.9 | 0.0 | 12.7 |
| Ling Ao | 75.9 | 4.3 | 0.0 | 19.8 |

The seasonal cluster composition adds physical structure to the frequency results in Section 4.4.2. Fuqing and Ling Ao were dominated by NEM receptor-oriented clusters, whereas Changjiang and Fangchenggang retained a larger IM2 contribution. The strong NEM concentration is consistent with the pressure gradient between the Siberian High and lower pressure over the South China Sea, which can strengthen northeasterly cold surges towards equatorial Southeast Asia (Fakaruddin et al., 2020; Ooi et al., 2011). Because cluster direction is reported using the trajectory TO convention, S, SSW, and SW mean trajectories correspond broadly to airflow originating from N, NNE, and NE.

The exceptional recurrence of Fuqing's Malaysia-relevant clusters can be further interpreted through **Taiwan Strait channelling**. Fuqing lies on the Fujian coast along the western margin of the Taiwan Strait. During NEM cold-air outbreaks, the low-level northeasterly flow is constrained between the Wuyi Mountains in southeastern China and Taiwan's Central Mountain Range. Lin et al. (2012) demonstrated that this topographic corridor enhances wind speed within the strait and accelerates the southward progression of post-frontal outflow. This mechanism can reduce lateral directional spread near the source and favour a coherent S–SSW exit from the strait into the northern South China Sea.

The proposed mechanism is consistent with three independent findings in the present study: Fuqing had the highest ensemble-supported receptor occurrence in Section 4.4.2; its relevant members were strongly concentrated in SSW–SW clusters; and it generated the largest number of persistent relevant days. In particular, the highly receptor-specific Fuqing 2022 C4 and Fuqing 2023 C1 clusters are compatible with episodic channelled transport rather than an omnipresent southward flow. Taiwan Strait channelling is therefore a credible source-proximal mechanism that helps explain why Fuqing remained the highest-priority Chinese source despite its greater straight-line distance from Malaysia.

This attribution remains mechanistic rather than causal proof. The annual clustering did not include a counterfactual simulation with Taiwan and Fujian topography removed. Furthermore, channelling explains the initial focusing and acceleration of the pathway but not its complete continuation to Malaysia. Downstream synoptic steering, boundary-layer structure, precipitation, and turbulent dispersion over the South China Sea determine whether the channelled air mass remains within the receptor corridor and whether a radioactive plume would retain appreciable concentration.

## Cluster validity and limitations

The common-distance silhouette coefficients ranged from 0.204 to 0.341 across the 18 annual analyses. Silhouette width compares within-cluster cohesion with nearest-cluster separation (Rousseeuw, 1987); the observed values indicate that some trajectory groups overlapped rather than forming perfectly discrete classes. However, mean between-cluster distance was 2.14–2.96 times the mean within-cluster distance. The solutions were therefore useful as summaries of representative flow geometry, but cluster boundaries should not be interpreted as physically discontinuous atmospheric states.

The official `DELPCT` criterion identifies a defensible stopping point in the hierarchical merging process, but the choice among several large TSV increases retains an interpretive element. The imposed eight-cluster ceiling also prioritised comparability and thesis readability. For auditability, the official `DELPCT` output, selected solution, cluster membership, and no more than the 15 most relevant diagnostic rows should be retained in the supplementary material rather than reproducing every merge step in the main chapter.

Trajectory uncertainty increases with duration because errors in the gridded meteorological wind field and interpolation accumulate along the path (Stohl & Seibert, 1998). Annual cluster means reduce reliance on an individual trajectory but do not eliminate this uncertainty. Furthermore, a trajectory is a centreline diagnostic and does not represent plume width, turbulent diffusion, radioactive decay, wet or dry deposition, or activity concentration. Cluster occurrence is conditional on a hypothetical release at the scheduled times; it is not an accident probability or radiological-risk probability.

The archived post-cluster relevance criterion differs from the ensemble occurrence screen used in Section 4.4.2. The cluster membership, mean paths, selected \(K\), and persistence of airflow regimes remain valid because they were derived before receptor labelling. If exact numerical comparison of receptor percentages across Sections 4.4.2 and 4.4.3 is required for the final thesis, the existing cluster memberships should be relabelled with one common receptor rule. This requires only post-processing of the stored trajectories and does not require rerunning HYSPLIT or the official clustering executable.

## Overall finding

The annual official-HYSPLIT clustering demonstrated that potential transport towards Malaysia was organised into recurring S, SSW, and SW airflow regimes from the four Chinese NPPs. Fuqing produced the largest relevant fraction and the greatest number of persistent relevant days, followed by Ling Ao, Changjiang, and Fangchenggang. Kudankulam and Madras contained many persistent airflow days but no persistent Malaysia-oriented regime. The principal China–Malaysia pathway was therefore a recurring and seasonally controlled South China Sea transport corridor rather than a collection of isolated trajectory events.

The analysis also showed that cluster size alone was an inadequate emergency-preparedness indicator. Some relatively small clusters were highly receptor-specific, including Fuqing 2022 C4, Fuqing 2023 C1, and Ling Ao 2022 C7. Preparedness scenario selection should therefore consider cluster occurrence, within-cluster receptor relevance, contribution to all relevant events, and persistence together. Persistent relevant dates provide a structured subset for the dispersion, deposition, and dose analyses in Sections 4.5 and 4.6 and for evaluating ERMS performance in Section 4.7.

## References cited in Section 4.4.3

Fakaruddin, F. J., Yip, W. S., Diong, J. Y., Dindang, A., Chang, N. K., & Abdullah, M. H. (2020). Occurrence of meridional and easterly surges and their impact on Malaysian rainfall during the northeast monsoon: A climatology study. *Meteorological Applications, 27*, e1836. https://doi.org/10.1002/met.1836

Hernández-Ceballos, M. A., Sangiorgi, M., García-Puerta, B., Montero, M., & Trueba, C. (2020). Dispersion and ground deposition of radioactive material according to airflow patterns for enhancing the preparedness to N/R emergencies. *Journal of Environmental Radioactivity, 216*, 106178. https://doi.org/10.1016/j.jenvrad.2020.106178

Lin, C.-Y., Sheng, Y.-F., Chen, W.-N., Wang, Z., Kuo, C.-H., Chen, W.-C., & Yang, T. (2012). The impact of channel effect on Asian dust transport dynamics: A case in southeastern Asia. *Atmospheric Chemistry and Physics, 12*, 271–285. https://doi.org/10.5194/acp-12-271-2012

NOAA Air Resources Laboratory. (2025). *HYSPLIT User's Guide: Trajectory special runs—Clustering*. https://www.ready.noaa.gov/hysplitusersguide/S255.htm

NOAA Air Resources Laboratory. (2025). *HYSPLIT trajectory clustering equations*. https://hysplit2.arl.noaa.gov/documents/Tutorial/html/traj_cluseqn.html

Ooi, S. H., Samah, A. A., & Braesicke, P. (2011). A case study of the Borneo vortex genesis and its interactions with the global circulation. *Journal of Geophysical Research: Atmospheres, 116*, D21116. https://doi.org/10.1029/2011JD015991

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7

Stein, A. F., Draxler, R. R., Rolph, G. D., Stunder, B. J. B., Cohen, M. D., & Ngan, F. (2015). NOAA's HYSPLIT atmospheric transport and dispersion modeling system. *Bulletin of the American Meteorological Society, 96*(12), 2059–2077. https://doi.org/10.1175/BAMS-D-14-00110.1

Stohl, A., & Seibert, P. (1998). Accuracy of trajectories as determined from the conservation of meteorological tracers. *Quarterly Journal of the Royal Meteorological Society, 124*, 1465–1484. https://doi.org/10.1002/qj.49712454907
