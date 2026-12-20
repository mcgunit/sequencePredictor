# Where the lottery data comes from

The year files in `data/trainingData/<game>/` are kept up to date by the pipeline from the lottery's API: see *Fetching data* in [docs/operations.md](../docs/operations.md). The exports below are the lottery's own yearly files. The daily run downloads one only for a game folder without a usable year file; the commands are kept here for a download by hand.

## Euromillions

The general link you will find below:

https://www.nationale-loterij.be/onze-spelen/euromillions/uitslagen-trekking/statistieken

To download a specific year api wise check command below for example the year 2023:

```
    wget https://prdlnboppreportsst.blob.core.windows.net/legal-reports/euromillions-gamedata-NL-2023.csv
```


## Lotto data

The general link you can find below.

https://www.nationale-loterij.be/onze-spelen/lotto/uitslagen-trekking/statistieken

To download the results of a certain year check the link below for example the year 2022:

```
    wget https://prdlnboppreportsst.blob.core.windows.net/legal-reports/lotto-gamedata-NL-2022.csv
```