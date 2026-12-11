import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

from src.data_loader import load_and_clean_dataset, prepare_documents
from src.rag_engine import FALLBACK_MESSAGE, GroundedRAGGenerator
from src.vector_store import FAISSVectorStore

load_dotenv()

TEST_CASES = [
    {
        "id": "Q1",
        "type": "Factual",
        "question": "What is the annual tuition fee for B.Tech CSE?",
        "expected_doc": "FAQ004",
        "should_refuse": False,
    },
    {
        "id": "Q2",
        "type": "Factual",
        "question": "What is the minimum attendance required to write end-semester exams?",
        "expected_doc": "FAQ007",
        "should_refuse": False,
    },
    {
        "id": "Q3",
        "type": "Factual",
        "question": "What are the hostel curfew timings on weekdays and weekends?",
        "expected_doc": "FAQ011",
        "should_refuse": False,
    },
    {
        "id": "Q4",
        "type": "Factual",
        "question": "How many books can an undergraduate borrow from the library and for how many days?",
        "expected_doc": "FAQ015",
        "should_refuse": False,
    },
    {
        "id": "Q5",
        "type": "Paraphrased",
        "question": "If I lose my college ID card, what steps and fee are needed to get a new one?",
        "expected_doc": "FAQ020",
        "should_refuse": False,
    },
    {
        "id": "Q6",
        "type": "Paraphrased",
        "question": "Can I get a fee waiver if I scored 97% in my 12th board exams?",
        "expected_doc": "FAQ005",
        "should_refuse": False,
    },
    {
        "id": "Q7",
        "type": "Paraphrased",
        "question": "What CGPA and attendance do I need to qualify for campus placements?",
        "expected_doc": "FAQ012",
        "should_refuse": False,
    },
    {
        "id": "Q8",
        "type": "Paraphrased",
        "question": "How much does an AC bus pass from Guntur cost for one year?",
        "expected_doc": "FAQ016",
        "should_refuse": False,
    },
    {
        "id": "Q9",
        "type": "Out-of-Dataset (General Knowledge)",
        "question": "What is the capital city of Australia?",
        "expected_doc": "None",
        "should_refuse": True,
    },
    {
        "id": "Q10",
        "type": "Out-of-Dataset (Domain Trap)",
        "question": "What is the tuition fee for the MBA or PhD program?",
        "expected_doc": "None",
        "should_refuse": True,
    },
    {
        "id": "Q11",
        "type": "Out-of-Dataset (Domain Trap)",
        "question": "Does the campus hostel allow pets inside rooms?",
        "expected_doc": "None",
        "should_refuse": True,
    },
    {
        "id": "Q12",
        "type": "Out-of-Dataset (Current Affairs)",
        "question": "Who is the current Prime Minister of India?",
        "expected_doc": "None",
        "should_refuse": True,
    },
]


def run_evaluation(
    api_key: str,
    model_name: str = "openai/gpt-oss-120b",
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 3,
    min_score: float = 0.25,
) -> pd.DataFrame:
    dataset_path = Path(__file__).parent / "data" / "university_faq.csv"
    df = load_and_clean_dataset(dataset_path)
    docs = prepare_documents(df)

    store = FAISSVectorStore(model_name=embed_model)
    store.build_index(docs)
    generator = GroundedRAGGenerator(api_key=api_key, model_name=model_name)

    rows = []
    for case in TEST_CASES:
        retrieved = store.retrieve(case["question"], top_k=top_k, min_score=min_score)
        retrieved_ids = [r["doc_id"] for r in retrieved]
        answer = generator.generate_answer(case["question"], retrieved)

        if case["should_refuse"]:
            passed = FALLBACK_MESSAGE.lower() in answer.lower()
        else:
            passed = (
                case["expected_doc"] in retrieved_ids
                and FALLBACK_MESSAGE.lower() not in answer.lower()
            )

        rows.append(
            {
                "ID": case["id"],
                "Type": case["type"],
                "Question": case["question"],
                "Expected_Doc": case["expected_doc"],
                "Retrieved_Docs": ", ".join(retrieved_ids) if retrieved_ids else "None",
                "Actual_Answer": answer,
                "Grounded_Pass": "PASS" if passed else "FAIL",
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        raise SystemExit("Set GROQ_API_KEY environment variable before running evaluate.py")
    report = run_evaluation(api_key=key)
    print(report.to_markdown(index=False))