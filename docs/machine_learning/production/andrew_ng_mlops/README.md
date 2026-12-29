# Andrew Ng's Machine Learning in Production

Study notes for the 40-video DeepLearning.AI playlist covering the introductory course in the former MLOps specialization. The numbers below follow the YouTube uploads. The current course syllabus also lists a final-project overview beyond the 40-video sequence. [YouTube playlist](https://www.youtube.com/playlist?list=PLkDaE6sCZn6GMoA0wbpJLi3t34Gd8l0aK) · [DeepLearning.AI syllabus](https://www.coursera.org/learn/introduction-to-machine-learning-in-production) · [Playlist index](https://coursya.com/courses/free-deeplearning-ai-introduction-to-machine-learning-in-production/)

Each lesson heading links to its video. The notes follow the course syllabus and the public lesson information, with original explanations and worked examples. Caption requests for all 40 videos returned empty responses, so the notes have not been verified against the YouTube transcripts.

| Start here | Videos | What you should be able to do |
|---|---|---|
| [Week 1 · Lifecycle and deployment](01_lifecycle_and_deployment.md) | 01–08 | Plan a launch, choose a rollout pattern, and monitor the model and its upstream dependencies |
| [Week 2 · Modeling and error analysis](02_modeling_and_error_analysis.md) | 09–24 | Establish a baseline, diagnose model errors, and choose data or model changes based on evidence |
| [Week 3 · Data definition and scoping](03_data_definition_and_scoping.md) | 25–40 | Design labels and splits, track data lineage, and estimate whether a project is feasible and worthwhile |

For hands-on engineering material on logging, Docker, Flask, and CI/CD, see the [companion production ML notes](../).

## How the pieces fit

Use scoping to connect a prediction to a decision and a measurable outcome. Define the data and label policy around that decision. Build a baseline and audit errors by slice before investing in improvements. Roll out the model gradually, monitor the system, and feed what you learn back into the data and modeling work.
