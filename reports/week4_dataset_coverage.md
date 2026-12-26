# Week 4 - Dataset and Catalog Coverage Analysis

## Student Interaction History
- Total students: 459
- Students with one interaction: 342
- Students with two or more interactions: 117
- Students with three or more interactions: 23

## Chronological Evaluation Split
- Eligible students: 117
- Training interactions: 141
- Held-out test interactions: 117
- High-engagement test interactions (>= 0.75): 32

## Training History
- One training interaction: 94 students
- Two training interactions: 22 students
- Three training interactions: 1 student

## Catalog Coverage
- Relevant test interactions available in training catalog: 25
- Relevant test interactions unavailable in training catalog: 7
- Catalog coverage: 78.12%

## Conclusion
The dataset has sparse interaction history and incomplete training-catalog
coverage. These limitations affect personalization and offline ranking
evaluation. Catalog-unavailable relevant items must be reported separately
from ranking failures. The NDCG@10 acceptance target of 0.55 remains unmet.
