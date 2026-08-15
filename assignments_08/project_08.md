# Week 8 Project: Supabase Setup and Cloud Cost Analysis

## Part A: Supabase Setup

**Setup status:** Complete and verified.

I created the `python200` project in East US (North Virginia). Its status is
healthy. The local `.env` file contains the project URL and anon/public key and
is ignored by Git. I did not put the database password or a service-role key in
the repository.

I confirmed these tables and columns in the Table Editor:

| Table | Expected columns |
| --- | --- |
| `weather_raw` | `date` (primary key), `temperature_2m_max`, `temperature_2m_min`, `precipitation_sum`, `wind_speed_10m_max`, `loaded_at` |
| `weather_enriched` | `date` (primary and foreign key), `good_for_running`, `confidence`, `llm_summary`, `enriched_at` |

Both tables display **Unrestricted**, confirming that Row Level Security is
disabled as required. Supabase warned that the SQL created tables without RLS;
I chose **Run without RLS** because that matches the assignment instructions.
The query then completed successfully with no rows returned.

## Part B: Cloud Cost Analysis

I built both estimates in the public AWS Pricing Calculator on August 15,
2026. They use the US East (N. Virginia) region, Linux, shared tenancy,
on-demand pricing, one instance of each type, and no Free Tier credits, support,
taxes, data transfer, or optional EC2 storage.

### Scenario A: Lightweight Compute

The `t3.micro` instance costs **$1.66 per month** at $0.0104 per hour for 160
hours. That low total was close to what I expected for a small instance that is
shut down outside working hours. The current calculator lists this instance as
2 vCPUs and 1 GiB of memory, although the assignment describes it as 1 vCPU.

[Open the saved Scenario A estimate](https://calculator.aws/#/estimate?id=5f49518a372f90fd44cdbe76cd909b2aa1958604)

### Scenario B: Heavy Analytics Workload

For the choices the prompt leaves open, I used PostgreSQL because Supabase also
uses PostgreSQL. I configured one Single-AZ `db.m5.large` instance at 100%
monthly utilization with 20 GB of gp3 storage. The S3 estimate represents 1 TB
(1,024 GB) stored in S3 Standard for the full month, with no requests or data
transfer included.

| Component | Configuration | Monthly cost |
| --- | --- | ---: |
| EC2 | `p3.2xlarge`, 730 hours, on-demand | $2,233.80 |
| RDS compute | PostgreSQL `db.m5.large`, Single-AZ | $129.94 |
| RDS storage | 20 GB gp3 | $2.30 |
| S3 | 1 TB S3 Standard | $23.55 |
| **Total** |  | **$2,389.59** |

The total surprised me because the GPU instance alone is $2,233.80, or about
93.5% of the whole estimate. Storage is inexpensive by comparison: even a full
terabyte in S3 is only $23.55 in this storage-only estimate.

### Comparison and Reflection

Scenario B costs about **1,436 times** as much as Scenario A. That difference
shows that a GPU instance is worth using when its speed is necessary and the
result creates enough value to justify the cost, but it should not sit idle for
ordinary CPU work. For a short experiment, I would start it only for the
training run and stop it immediately afterward.

While exploring the calculator, I noticed that the RDS form initially selected
Multi-AZ deployment, RDS Proxy, Database Insights, and 100 GB of gp2 storage.
Those defaults described a more resilient and feature-rich database than this
scenario requested, but they also raised the estimate. This showed me that a
calculator total is meaningful only when I record and review its assumptions.

## Video

**Video link:** [Python 200 Homework Assignment 8](https://drive.google.com/file/d/1qUZAgjSkHOHGqN_QKJmETbXOKKoZSfR2/view?usp=sharing)

The recording shows the Supabase project overview, both tables in the Table
Editor, the API settings page, and both completed AWS Pricing Calculator
estimates.
