# Task 02: Data Cleaning and EDA

> **Synthetic practice data.** The dataset is randomly generated. Findings are NOT real-world statistics.

## Objective
Clean a Titanic-inspired passenger dataset and explore what relates to survival.

## Dataset
`dataset/passengers.csv`, 620 rows (600 passengers + 20 duplicates): Passenger_ID, Age, Gender, Ticket_Class, Fare, Embarked, Survived. Missing values were added on purpose. Higher survival for women, children and 1st class was built into the generator.

## Technologies
Python 3, VS Code

## Libraries
pandas, numpy, matplotlib, seaborn

## Installation
From this task folder:

```bash
pip install -r requirements.txt
```

## How to run
```bash
python main.py
```
The dataset is created automatically if `dataset/` has no CSV file. Results go to `outputs/`.
To regenerate the data, delete the CSV and run again.

## Methodology
1. Count missing values and duplicates.
2. Remove duplicate rows.
3. Fill Age and Fare with the median of the ticket class, and Embarked with the most common value.
4. Compute statistics and survival rates.
5. Plot the results and a correlation heatmap.

## Expected visualizations
- `survival_by_gender.png`, `survival_by_ticket_class.png`, `survival_by_age_group.png`
- `age_by_survival.png`
- `correlation_heatmap.png`

CSV files include `cleaned_passengers.csv`, `descriptive_statistics.csv` and the survival tables.

## Key findings
- 20 duplicates were removed, leaving 600 rows with no missing values.
- Female survival was 76.1% and male survival 24.6%.
- 1st class survival was 55.9%; 2nd and 3rd class were both 40.7%.
- Children aged 0-12 (53.6%) survived more often than ages 19-40 (41.2%).
- The 61+ group has only 4 passengers, too few to draw a conclusion.

## Conclusion
Gender has the clearest relationship with survival in this synthetic data. Correlation does not prove cause.
