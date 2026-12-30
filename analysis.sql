-- name: hourly_performance
-- Volume, value, fraud rate (basis points) and change against the previous hour
WITH hourly AS (
  SELECT CAST(Time / 3600 AS INT) AS hour_no, COUNT(*) AS txns, SUM(Amount) AS value,
         SUM(Class) AS frauds
  FROM transactions GROUP BY 1
)
SELECT hour_no, txns, ROUND(value, 2) AS value, frauds,
       ROUND(10000.0 * frauds / txns, 2) AS fraud_bps,
       txns - LAG(txns) OVER (ORDER BY hour_no) AS txn_change,
       SUM(frauds) OVER (ORDER BY hour_no) AS cumulative_frauds
FROM hourly ORDER BY hour_no;

-- name: amount_bands
-- Where is fraud concentrated by transaction size?
WITH banded AS (
  SELECT Class, Amount,
         CASE WHEN Amount < 10 THEN '1: under 10' WHEN Amount < 100 THEN '2: 10-99'
              WHEN Amount < 500 THEN '3: 100-499' ELSE '4: 500+' END AS band
  FROM transactions
)
SELECT band, COUNT(*) AS txns, SUM(Class) AS frauds,
       ROUND(10000.0 * SUM(Class) / COUNT(*), 2) AS fraud_bps,
       ROUND(SUM(Amount * Class), 2) AS fraud_value,
       ROUND(100.0 * SUM(Amount * Class) / SUM(SUM(Amount * Class)) OVER (), 1) AS share_of_fraud_value
FROM banded GROUP BY band ORDER BY band;
