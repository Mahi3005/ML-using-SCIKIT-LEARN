import pandas as pd
import numpy as np

marks={
  "maths":90,
  "science":80,
  "english":70,
  "physics":80,
  "cs":97

}

series=pd.Series(marks)

print(series)
print(series.mean())
print(series[series>80])
print(series+5)