# Chapter 4.4 trajectory robustness analysis

## Scope and provenance

This analysis used only existing TDUMP files in `cluster_output/Trajectory_TXT`.
No new HYSPLIT trajectory was generated. ERA5, GDAS and NCEP were compared only
when the identical launch timestamp was readable and the trajectory duration
was at least 114 h in all three archives. The final balanced set contained
10,786 common launches: Changjiang (1,683), Fangchenggang (1,614), Fuqing
(1,738), Kudankulam (2,023), Ling Ao (1,739) and Madras (1,989). No raw TDUMP
parse failure occurred; the reduction from common filenames was caused by the
full-length requirement.

## 4.4.1 Meteorological trajectory consistency

The parallelism index was calculated from the cosine similarity of successive
trajectory-path vectors at common HYSPLIT ages and transformed to a 0–1 scale.
A value of 1 denotes parallel segment motion and 0 denotes opposite segment
motion. For every group, the outputs report the mean, standard deviation,
median, first and third quartiles, IQR, and a percentile 95% bootstrap interval
for the mean based on 5,000 resamples.

| NPP | Common launches | Mean | Median | IQR | 95% bootstrap CI of mean |
|---|---:|---:|---:|---:|---:|
| Changjiang | 1,683 | 0.769 | 0.783 | 0.172 | 0.764–0.775 |
| Fangchenggang | 1,614 | 0.762 | 0.775 | 0.164 | 0.757–0.768 |
| Fuqing | 1,738 | 0.785 | 0.791 | 0.183 | 0.779–0.790 |
| Kudankulam | 2,023 | 0.799 | 0.817 | 0.190 | 0.794–0.804 |
| Ling Ao | 1,739 | 0.793 | 0.806 | 0.157 | 0.788–0.799 |
| Madras | 1,989 | 0.787 | 0.793 | 0.146 | 0.782–0.791 |

Across all NPPs, ERA5–GDAS was the most consistent pair (median 0.826), followed
by GDAS–NCEP (0.804) and ERA5–NCEP (0.803). The pooled three-dataset median was
0.795. The result indicates generally coherent large-scale transport, but the
non-negligible IQRs show that agreement was event-dependent rather than
uniformly high.

SWM had the highest pooled three-dataset consistency (median 0.813; IQR 0.138),
followed by NEM (0.800; IQR 0.186), IM2 (0.797; IQR 0.168) and IM1 (0.722; IQR
0.153). The lower IM1 result indicates greater dataset sensitivity during the
transition from the northeast to southwest monsoon. Launches at 12 UTC were
slightly more consistent than 00 UTC (median 0.799 versus 0.790), but this
difference was small relative to event-to-event variability.

The highest source-specific seasonal median was obtained for Kudankulam during
SWM (0.864). Fuqing was most consistent during IM2 (0.838) and NEM (0.835),
whereas the Indian sources were least consistent during IM1 (Kudankulam 0.674;
Madras 0.695). These results support reporting consistency by source and season,
rather than using one pooled index as evidence of universal agreement.

**Suggested caption — Figure 4.4.1.** Three-meteorological-dataset trajectory
parallelism for common ERA5, GDAS and NCEP launch dates. Points show the mean,
shaded bands show the interquartile range, and error bars show the percentile
95% bootstrap confidence interval of the mean (5,000 resamples).

## 4.4.2 Sensitivity of trajectory relevance to Malaysia

### Overall transport-direction distribution

Before applying the Malaysia-receptor criteria, the integrated transport
bearing of every balanced common-date trajectory was grouped into eight
45-degree directional sectors. These bearings represent the net direction of
the trajectory pathway and must not be interpreted as instantaneous surface
wind direction.

**Table 4.4.2-1. Dominant integrated trajectory-transport sector for each NPP,
based on common ERA5, GDAS and NCEP launch dates from 2022 to 2024.**

| NPP | Dominant sector | Percentage (%) | Secondary directional characteristics |
|---|---|---:|---|
| Changjiang | SW | 27.6 | NE 22.4%; N 20.9% |
| Fangchenggang | SW | 23.6 | NE 23.4%; N 20.3% |
| Fuqing | **SW** | **38.6** | W 17.4%; NE 13.7% |
| Kudankulam | **NE** | **33.0** | N 15.4%; W 14.3% |
| Ling Ao | SW | 25.7 | N 20.2%; NE 18.5% |
| Madras | NE | 26.4 | N 19.8%; W 17.5% |
| **All NPPs** | **SW** | **23.7** | NE 23.2%; N 18.0% |

When all sources were pooled, the south-westerly sector was nominally the most
frequent (23.7%), but it exceeded the north-easterly sector (23.2%) by only 0.5
percentage points. The pooled distribution was therefore bimodal rather than
strongly unidirectional. Its low mean resultant length (`R = 0.208`) further
shows that a single circular mean is not an adequate representation of all six
sources. The physically meaningful result is source-dependent: all four Chinese
NPPs had a south-westerly modal sector, whereas Kudankulam and Madras had a
north-easterly modal sector. Fuqing displayed the clearest south-westerly
preference (38.6%), while Fangchenggang was nearly balanced between south-west
and north-east.

This directional result should be distinguished from Malaysia relevance. A
trajectory may occupy a south-westerly or north-easterly sector without
intersecting or approaching Malaysia. The receptor-specific classification
below therefore provides the second and more restrictive stage of the analysis.

Receptor classification used the Malaysia polygon and the source-specific
angular sector. Four mutually exclusive outcomes were retained:

1. **Direct intersection:** the trajectory line intersected the Malaysia
   polygon.
2. **Probable approach:** no direct intersection occurred, but the trajectory
   was angularly aligned and its nearest distance was within the tested buffer,
   or it approached Malaysia and its endpoint was within `buffer + 50 km`.
3. **Directionally relevant:** the trajectory was aligned and approaching but
   remained outside the probable-approach distance.
4. **Not relevant:** none of the preceding criteria was met.

Only the distance buffer was varied (50, 100, 150 and 200 km); the angular
sector was held constant. This isolates sensitivity to spatial tolerance and
prevents a larger buffer from also weakening the direction criterion.

At the primary 100 km buffer, the percentages were:

| NPP | Met | Direct (%) | Probable (%) | Directional (%) | Not relevant (%) |
|---|---|---:|---:|---:|---:|
| Changjiang | ERA5 | 2.38 | 0.53 | 7.90 | 89.19 |
| Changjiang | GDAS | 1.01 | 0.89 | 15.45 | 82.65 |
| Changjiang | NCEP | 2.32 | 1.60 | 6.30 | 89.78 |
| Fangchenggang | ERA5 | 0.81 | 0.74 | 10.10 | 88.35 |
| Fangchenggang | GDAS | 0.19 | 0.68 | 11.46 | 87.67 |
| Fangchenggang | NCEP | 1.05 | 0.31 | 7.43 | 91.20 |
| Fuqing | ERA5 | 5.93 | 3.39 | 15.71 | 74.97 |
| Fuqing | GDAS | 4.32 | 2.53 | 19.97 | 73.19 |
| Fuqing | NCEP | 6.16 | 5.06 | 22.84 | 65.94 |
| Kudankulam | ERA5 | 0.00 | 0.00 | 2.47 | 97.53 |
| Kudankulam | GDAS | 0.00 | 0.00 | 3.11 | 96.89 |
| Kudankulam | NCEP | 0.00 | 0.05 | 4.05 | 95.90 |
| Ling Ao | ERA5 | 3.39 | 2.30 | 9.03 | 85.28 |
| Ling Ao | GDAS | 2.01 | 2.30 | 15.47 | 80.22 |
| Ling Ao | NCEP | 4.89 | 3.05 | 13.46 | 78.61 |
| Madras | ERA5 | 0.00 | 0.00 | 1.06 | 98.94 |
| Madras | GDAS | 0.00 | 0.00 | 1.26 | 98.74 |
| Madras | NCEP | 0.00 | 0.00 | 0.96 | 99.04 |

Fuqing was the most consistently receptor-relevant source. Its combined direct
and probable fraction at 100 km was 9.32% (ERA5), 6.85% (GDAS) and 11.22%
(NCEP). Ling Ao ranked second at 5.69%, 4.31% and 7.94%, respectively. The
corresponding fractions were lower for Changjiang and Fangchenggang. Direct
intersection was absent for Madras and Kudankulam in the balanced common-date
sample, apart from a marginal 0.05% NCEP probable-approach fraction for
Kudankulam.

Increasing the buffer mainly transferred cases from `directionally relevant`
to `probable approach`; it did not change direct intersections. For example,
Fuqing probable-approach fractions increased from 2.65% to 5.52% for ERA5,
1.84% to 4.37% for GDAS, and 3.05% to 8.52% for NCEP between 50 and 200 km.
The broad NPP ranking was therefore stable to the tested buffer, although the
absolute probable fraction was buffer-sensitive. This ranking stability is a
stronger result than a conclusion derived from one arbitrary buffer alone.

**Suggested caption — Figure 4.4.2.** Sensitivity of receptor-proximal
trajectory classification to the Malaysia approach buffer for ERA5, GDAS and
NCEP on identical common launch dates. The plotted proportion combines direct
intersection and probable approach; all four mutually exclusive categories are
reported in the accompanying table.

## 4.4.3 Stability of the archived HYSPLIT clusters

### Persistent airflow days within each cluster

Following the structure used in previous multi-year airflow-clustering studies,
cluster persistence was evaluated from the paired daily launches. A persistent
day was recorded when the 00 and 12 UTC trajectories were assigned to the same
official HYSPLIT cluster. The numerator was the number of such days within each
cluster, while the denominator was the number of complete 00/12 UTC launch-pair
days available for that NPP–year.

Because the official HYSPLIT procedure was run independently for 2022, 2023 and
2024, cluster labels were not assumed to be interchangeable between years. For
example, Fuqing C1 in 2022 is not automatically equivalent to Fuqing C1 in
2023. The paper-style tables are therefore presented separately for each of the
18 NPP–year campaigns. In each table, columns represent the official clusters,
the first rows provide cluster direction and total persistent days, and the
remaining rows partition those persistent days among NEM, IM1, SWM and IM2.
This retains the requested tabular structure without creating artificial
cross-year cluster correspondence.

The complete set is provided in
`Table_4_4_3_persistent_days_by_cluster.md`, with a machine-readable long-format
version in `Table_4_4_3_persistent_days_by_cluster.csv`.

The annual official HYSPLIT memberships already archived for ERA5 were retained
as the reference result. For each NPP–year, trajectories were resampled with
replacement 200 times. A same-*k* K-means surrogate was fitted to standardised
6-hour full-path coordinates, predicted labels were matched to the official
labels by maximum-overlap assignment, and stability was quantified by:

- adjusted Rand index (ARI);
- proportion retaining the same matched cluster;
- weighted dominant-direction stability on a 0–1 scale;
- bootstrap cluster occurrence frequency and 95% interval; and
- variation of the official selected-k DELPCT across 2022–2024.

Across the three annual campaigns, median ARI by NPP ranged from 0.374
(Changjiang) to 0.663 (Madras), while the median matched same-cluster fraction
ranged from 0.599 to 0.829. The best individual annual ARI was Madras 2024
(0.707; 95% bootstrap interval 0.619–0.804), whereas Ling Ao 2023 was least
stable (0.339; 0.304–0.393). Thus, the exact membership partition was only
moderately reproducible and should not be interpreted as a fixed natural
taxonomy.

In contrast, dominant transport direction was robust: annual median stability
ranged from 0.860 (Changjiang 2024) to 0.981 (Madras 2024). This distinction is
important. Cluster boundaries and membership can shift under resampling even
when the primary transport direction remains physically consistent. The median
absolute difference between official and bootstrap cluster occurrence was
approximately 3.1–4.9 percentage points by NPP, although the largest
cluster-specific difference reached 12.8 percentage points for Fuqing.

Selected-k DELPCT showed the smallest three-year range for Changjiang (2.55
percentage points) and Madras (2.60), and the largest for Kudankulam (7.86) and
Fuqing (6.31). Consequently, cluster-number diagnostics and individual cluster
frequencies are less stable than the broad directional interpretation.

This bootstrap is a stability diagnostic against the archived official HYSPLIT
partition; it is not presented as 200 official HYSPLIT executable reruns. The
available official annual reference memberships are ERA5-based. ERA5, GDAS and
NCEP are all included in Sections 4.4.1 and 4.4.2, but the cluster-stability
claim must remain explicitly limited to the archived ERA5 clustering.

**Suggested caption — Figure 4.4.3.** Bootstrap stability of annual archived
official HYSPLIT trajectory partitions. Boxplots summarise 200 resamples per
NPP–year for adjusted Rand index, matched same-cluster fraction and weighted
dominant-direction stability. Re-clustering used a same-number-of-clusters
path-space surrogate and did not replace the official HYSPLIT memberships.

## Overall defensible conclusion for Section 4.4

The common-date analysis shows that the broad transport signal is reproducible
across meteorological datasets, especially during SWM and NEM, but agreement is
not perfect and is weakest during IM1. Receptor relevance is dominated by the
Chinese sources, particularly Fuqing and Ling Ao, and this source ranking is
retained across the 50–200 km sensitivity range. Cluster resampling further
shows that dominant direction is more robust than exact cluster membership.
Accordingly, Chapter 4.4 should base its principal physical conclusions on
transport direction, common-date agreement and receptor-class stability, while
treating exact cluster labels and cluster counts as secondary descriptive
results.
