
-- ============================================================
-- CREDIT RISK ANALYSIS
-- SQL BUSINESS QUESTIONS
-- ============================================================


-- 1. OVERALL DEFAULT RATE
-- How many customers defaulted on their credit card payments?

SELECT
    COUNT(*) AS total_customers,

    SUM(default_payment_next_month) AS defaulted_customers,

    COUNT(*) - SUM(default_payment_next_month)
        AS non_defaulted_customers,

    ROUND(
        100.0 * AVG(default_payment_next_month), 2
    ) AS default_rate_pct

FROM credit_card_clients;


-- ============================================================
-- 2. DEFAULT RATE BY GENDER
-- Are male or female customers more likely to default?
-- ============================================================

SELECT
    CASE
        WHEN sex = 1 THEN 'Male'
        WHEN sex = 2 THEN 'Female'
        ELSE 'Other'
    END AS gender,

    COUNT(*) AS total_customers,

    SUM(default_payment_next_month) AS defaulted_customers,

    ROUND(
        100.0 * AVG(default_payment_next_month), 2
    ) AS default_rate_pct

FROM credit_card_clients

GROUP BY sex

ORDER BY default_rate_pct DESC;


-- ============================================================
-- 3. DEFAULT RATE BY EDUCATION
-- Does educational background relate to default risk?
-- ============================================================

SELECT
    CASE
        WHEN education = 0 THEN 'Unspecified'
        WHEN education = 1 THEN 'Graduate School'
        WHEN education = 2 THEN 'University'
        WHEN education = 3 THEN 'High School'
        WHEN education = 4 THEN 'Others'
        WHEN education IN (5, 6) THEN 'Unknown'
        ELSE 'Other/Unmapped'
    END AS education_level,

    COUNT(*) AS total_customers,

    SUM(default_payment_next_month) AS defaulted_customers,

    ROUND(
        100.0 * AVG(default_payment_next_month), 2
    ) AS default_rate_pct

FROM credit_card_clients

GROUP BY education

ORDER BY default_rate_pct DESC;


-- ============================================================
-- 4. DEFAULT RATE BY MARITAL STATUS
-- Does marital status relate to default risk?
-- ============================================================

SELECT
    CASE
        WHEN marriage = 0 THEN 'Unspecified'
        WHEN marriage = 1 THEN 'Married'
        WHEN marriage = 2 THEN 'Single'
        WHEN marriage = 3 THEN 'Others'
        ELSE 'Other/Unmapped'
    END AS marital_status,

    COUNT(*) AS total_customers,

    SUM(default_payment_next_month) AS defaulted_customers,

    ROUND(
        100.0 * AVG(default_payment_next_month), 2
    ) AS default_rate_pct

FROM credit_card_clients

GROUP BY marriage

ORDER BY default_rate_pct DESC;


-- ============================================================
-- 5. DEFAULT RATE BY REPAYMENT STATUS
-- How does the most recent repayment status relate to default?
-- ============================================================

SELECT
    pay_0 AS repayment_status,

    COUNT(*) AS total_customers,

    SUM(default_payment_next_month) AS defaulted_customers,

    ROUND(
        100.0 * AVG(default_payment_next_month), 2
    ) AS default_rate_pct

FROM credit_card_clients

GROUP BY pay_0

ORDER BY pay_0;


-- ============================================================
-- 6. DEFAULT RATE BY CREDIT-LIMIT BAND
-- Does credit limit relate to default risk?
-- ============================================================

WITH customer_credit_bands AS (

    SELECT
        CASE
            WHEN limit_bal <= 50000 THEN '<=50K'
            WHEN limit_bal <= 100000 THEN '50K-100K'
            WHEN limit_bal <= 200000 THEN '100K-200K'
            WHEN limit_bal <= 300000 THEN '200K-300K'
            WHEN limit_bal <= 500000 THEN '300K-500K'
            ELSE '>500K'
        END AS credit_limit_band,

        CASE
            WHEN limit_bal <= 50000 THEN 1
            WHEN limit_bal <= 100000 THEN 2
            WHEN limit_bal <= 200000 THEN 3
            WHEN limit_bal <= 300000 THEN 4
            WHEN limit_bal <= 500000 THEN 5
            ELSE 6
        END AS band_order,

        default_payment_next_month

    FROM credit_card_clients
)

SELECT
    credit_limit_band,

    COUNT(*) AS total_customers,

    SUM(default_payment_next_month) AS defaulted_customers,

    ROUND(
        100.0 * AVG(default_payment_next_month), 2
    ) AS default_rate_pct

FROM customer_credit_bands

GROUP BY credit_limit_band, band_order

ORDER BY band_order;


-- ============================================================
-- 7. DEFAULT RATE BY NUMBER OF DELAYED MONTHS
-- Are customers with repeated repayment delays more likely
-- to default?
-- ============================================================

SELECT
    num_delayed_months,

    COUNT(*) AS total_customers,

    SUM(default_payment_next_month) AS defaulted_customers,

    ROUND(
        100.0 * AVG(default_payment_next_month), 2
    ) AS default_rate_pct

FROM credit_card_clients

GROUP BY num_delayed_months

ORDER BY num_delayed_months;


-- ============================================================
-- 8. DEFAULT RATE BY MAXIMUM REPAYMENT STATUS
-- Does the highest positive repayment-status code relate
-- to default risk?
-- ============================================================

SELECT
    max_payment_delay,

    COUNT(*) AS total_customers,

    SUM(default_payment_next_month) AS defaulted_customers,

    ROUND(
        100.0 * AVG(default_payment_next_month), 2
    ) AS default_rate_pct

FROM credit_card_clients

GROUP BY max_payment_delay

ORDER BY max_payment_delay;


-- ============================================================
-- 9. AVERAGE BILL AMOUNTS BY DEFAULT STATUS
-- How do average bill amounts differ between customers
-- who defaulted and those who did not?
-- ============================================================

SELECT
    CASE
        WHEN default_payment_next_month = 1 THEN 'Defaulted'
        ELSE 'Did Not Default'
    END AS customer_status,

    COUNT(*) AS total_customers,

    ROUND(AVG(avg_bill_amt), 2) AS avg_monthly_bill,

    ROUND(AVG(avg_pay_amt), 2) AS avg_monthly_payment

FROM credit_card_clients

GROUP BY default_payment_next_month;


-- ============================================================
-- 10. AVERAGE CREDIT LIMIT BY DEFAULT STATUS
-- Do defaulted customers have different credit limits?
-- ============================================================

SELECT
    CASE
        WHEN default_payment_next_month = 1 THEN 'Defaulted'
        ELSE 'Did Not Default'
    END AS customer_status,

    COUNT(*) AS total_customers,

    ROUND(AVG(limit_bal), 2) AS average_credit_limit,

    ROUND(MIN(limit_bal), 2) AS minimum_credit_limit,

    ROUND(MAX(limit_bal), 2) AS maximum_credit_limit

FROM credit_card_clients

GROUP BY default_payment_next_month;


-- ============================================================
-- END OF BUSINESS QUESTIONS
-- ============================================================
