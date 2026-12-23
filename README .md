# Mobile Phone Price Prediction

**Data Science Internship · Project 4**

How closely can a phone’s specifications predict its listed price? I compared three models on 531 listings. The random forest had the lowest mean absolute error at **₹2,998**, a 58% reduction compared with predicting the median price. It was much less reliable for premium phones.

[Open the notebook](Mobile_Prices.ipynb) · [Read the project report](Mobile_Price_Report.pdf) · [View individual predictions](predictions.csv)

## Results

Each listing was tested once using five-fold grouped cross-validation. Listings with the same brand and numeric specifications stayed in the same fold, so different colours of a matching configuration could not appear on both sides of a split.

| Model | Mean absolute error | Root mean squared error | R² |
|---|---:|---:|---:|
| Training-set median | ₹7,210 | ₹11,129 | −0.055 |
| Ridge regression | ₹3,597 | ₹6,490 | 0.641 |
| **Random forest (180 trees)** | **₹2,998** | **₹5,646** | **0.729** |

The random forest’s median absolute error was ₹1,526. A smaller number of large misses pulled the average up. For the 485 phones listed below ₹30,000, the average absolute error was ₹2,080. For the 46 phones listed at ₹30,000 or more, it rose to **₹12,681**.

![Listed and predicted prices in thousands of rupees. Points below the diagonal are underestimates.](errors.png)

## Which specifications mattered most?

I shuffled one feature at a time in the held-out data and measured how much the forest’s prediction error increased. Each feature was shuffled eight times per fold.

| Feature | Average increase in absolute error |
|---|---:|
| Front camera resolution | ₹2,350 |
| Battery capacity | ₹953 |
| Storage capacity | ₹772 |

![Permutation importance for all ten features, measured by the change in mean absolute error](drivers.png)

RAM also showed a clear price pattern. Median prices rose from ₹6,299 for 2 GB to ₹21,999 for 8 GB. Phones with more RAM often differ in other specifications too, so this gap cannot tell us how much a RAM upgrade alone is worth.

![Median listed phone price for each RAM tier from 2 GB to 8 GB](ram.png)

**Pricing recommendation:** Use the model as a starting point for mainstream phones. Compare similar brands and storage tiers, then check current competitor listings before pricing premium models. The feature rankings measure predictive value and cannot justify a fixed surcharge per megapixel or GB.

## Run the project

### Google Colab

1. Download [Mobile_Prices.ipynb](Mobile_Prices.ipynb).
2. Open [Google Colab](https://colab.research.google.com/) and choose **File → Upload notebook**.
3. Choose **Runtime → Run all**. The notebook includes the dataset and writes `phones.csv` to the working directory.
4. Change the values in the final cell to estimate another phone’s price. The notebook requires scikit-learn 1.6 or newer.

```python
price = estimate(
    storage=128, ram=6, battery=5000,
    rear=50, front=16, ai=0, height=16.5,
    brand="vivo", processor="dimensity 6020", colour="black"
)
print(f"Estimated price: ₹{price:,}")
```

The recorded run returned **₹16,132** for this example. The function uses the final model fitted on all cleaned rows after evaluation.

### Local Python

Use Python 3.11 or 3.12 in a virtual environment. Run these commands from the project directory with `phones.csv` present.

```bash
python -m pip install -r requirements.txt
python analysis.py
```

The script regenerates the cleaned data, predictions, metrics and charts. To rebuild the PDF, run `python report.py` after the analysis. On Windows, adjust the DejaVu Sans font paths in `report.py` first.

## Data preparation

- Reconstructed 541 listings from the 13-page internship dataset, `data.pdf`. The source column labelled “Prize” was interpreted as price in Indian rupees.
- Standardised text, converted numeric fields and removed 10 duplicate listings after excluding the source ID. The remaining prices ranged from ₹920 to ₹80,999.
- Extracted brand from model text. Used storage and RAM in GB, battery capacity in mAh, camera resolutions in MP, an AI lens flag and height in the source units.
- Flagged two unusually large height values of 41.94. Each training fold supplied its own median for imputation. Numeric scaling and one-hot encoding of brand, processor and colour were also fitted within each training fold.
- Excluded the source ID and full model name from prediction. Some model and processor names were clipped in the PDF, and some processor entries contain operating system names.

## Project files

| Files | Purpose |
|---|---|
| [Mobile_Prices.ipynb](Mobile_Prices.ipynb) and [analysis.py](analysis.py) | Notebook and Python versions of the analysis |
| [phones.csv](phones.csv) and [clean.csv](clean.csv) | Extracted listings and cleaned data before fold-specific imputation |
| [metrics.csv](metrics.csv), [predictions.csv](predictions.csv) and [importance.csv](importance.csv) | Model comparisons, held-out estimates and feature importance by fold |
| [report.py](report.py) and [build.py](build.py) | Generate the report and rebuild the notebook |
| [glyph.py](glyph.py) and [table.py](table.py) | Optional reconstruction from the original internship PDF |
| [requirements.txt](requirements.txt) | Python dependencies |

To repeat the optional extraction, place the original `data.pdf` in the project folder and run `python glyph.py` followed by `python table.py`. These scripts depend on the original PDF layout. Use only the intermediate `rows.pkl` generated by your own run.

## Further reading

- [Feature extraction techniques — Analytics Vidhya](https://www.analyticsvidhya.com/blog/2021/04/guide-for-feature-extraction-techniques/)
- [All About Categorical Variable Encoding — Towards Data Science](https://towardsdatascience.com/all-about-categorical-variable-encoding-305f3361fd02/)

## Author

**Kanishk Sharma**

[GitHub](https://github.com/kanishksharma-gif) · [LinkedIn](https://www.linkedin.com/in/kanishk-sharma-7a1a98394/)
