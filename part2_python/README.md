**Part 2 -- Data Engineering and Traffic Analytics**



**Overview**



This part of the Smart City Traffic Intelligence Systems project focuses on data cleaning, feature engineering, traffic visualisation and interactive traffic analysis using Python.

Tasks

**1. Data Cleaning (pipeline.py**) -- Loads the raw CSV, validates the schema, standardises categorical values, removes duplicates and handles invalid sensor readings using median imputation.



**2. Feature Engineering (feature\_engineering.py)** -- Creates time features, cyclical encodings, weather indicators, scaled numerical features and quartile-based congestion categories. Also creates a proxy accident-risk label using congestion and adverse weather.

**3. Traffic Visualisation (traffic\_visualization.py)** -- Generates three Matplotlib charts: hourly traffic, weekday versus weekend traffic and traffic by weather condition.

**4. Traffic Analytics Application (traffic\_app.py)** -- Provides console-based queries for specific dates and times, high-traffic hours and weekday versus weekend traffic.



**Requirements**

**(bash)**

* pip install pandas numpy matplotlib
* 

**How to Run**

Run the following commands from the Capstone root folder:



python part2\_python/pipeline.py

python part2\_python/feature\_engineering.py

python part2\_python/traffic\_visualization.py

python part2\_python/traffic\_app.py





**The raw dataset Metro\_Interstate\_Traffic\_Volume.csv is located in the Capstone root folder.**

**Outputs**

\- data/cleaned\_traffic.csv -- Cleaned dataset.

\- data/traffic\_features.csv -- Feature-engineered dataset.

\- figures/ -- Three traffic visualisations.

\- pipeline.log -- Data pipeline execution logs.

\- figures/Data Visualization Interpretation Part 2- Task 3.docx -- Interpretations of the three charts.



* part2\_methodology\_and\_findings.pdf -- has all the key findings and insights for part2.



The application displays query results directly in the console.

**Logging**

Python logging records data loading, cleaning operations, feature engineering, saved figures, application commands and errors. Intermediate feature calculations are logged at DEBUG level.

Limitations

The dataset represents historical traffic on a single highway corridor. The accident-risk label is a proxy based on congestion and weather, not actual accident records.

