from pathlib import Path
from src.analytics_agent import read_dataset, clean_dataset
from src.document_loader import load_one_file

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {
    "Average claim amount": 'SELECT ROUND(AVG("ClaimAmount"), 2) AS average_claim FROM dataset',
    "Total claims by region": 'SELECT "Region", SUM("ClaimAmount") AS total_claim FROM dataset GROUP BY "Region" ORDER BY total_claim DESC',
    "Monthly claim trend": 'SELECT substr("ClaimDate",1,7) AS month, SUM("ClaimAmount") AS total_claim FROM dataset GROUP BY month ORDER BY month',
    "Claims by status": 'SELECT "ClaimStatus", COUNT(*) AS claim_count FROM dataset GROUP BY "ClaimStatus" ORDER BY claim_count DESC',
    "Claims above review threshold": 'SELECT "ClaimID", "ClaimAmount", "ClaimStatus", "ReviewRequired" FROM dataset WHERE "ClaimAmount" > 50000 ORDER BY "ClaimAmount" DESC',
    "Regional ranking (window function)": 'WITH totals AS (SELECT "Region", SUM("ClaimAmount") AS total FROM dataset GROUP BY "Region") SELECT "Region", total, DENSE_RANK() OVER (ORDER BY total DESC) AS rank FROM totals ORDER BY rank',
}

def sample_data():
    path = ROOT / "data" / "sample_claims.csv"
    return clean_dataset(read_dataset(path.name, path.read_bytes()))

def sample_documents():
    return [doc for path in sorted((ROOT / "data" / "sample_docs").glob("*_*.txt")) for doc in load_one_file(path)]
