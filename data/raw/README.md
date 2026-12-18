# Raw data

`SeoulBikeData.csv` — Seoul Bike Sharing Demand, S. Easwaramoorthy (2020), UCI Machine Learning Repository,
<https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand>, doi:10.24432/C5F62R, licensed CC BY 4.0.

- 8,760 hourly records × 14 columns, 1 December 2017 – 30 November 2018
- Encoding: Latin-1 (keeps the `°C` unit symbols)
- SHA-256: `373339b71a8935d69e9af0abf26a70744632119862eeb3919efb389a7b749c60`

The file is kept byte-for-byte unchanged. The notebook verifies the checksum before any analysis and restores
the file from an embedded compressed copy if it is missing (for example in a fresh Google Colab session).
