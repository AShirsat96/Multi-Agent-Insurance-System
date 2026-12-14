"""Curated offline insurance FAQ knowledge base and TF-IDF / optional ChromaDB retriever."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

INSURANCE_FAQS: List[Dict[str, str]] = [
    {
        "id": "FAQ-01",
        "category": "Core Concepts",
        "question": "What is an insurance deductible and how does it work?",
        "answer": (
            "A deductible is the out-of-pocket amount you agree to pay toward a covered claim "
            "before your insurer pays the remaining eligible loss. For example, on a $3,000 "
            "covered repair with a $500 deductible, you pay $500 and the insurer pays $2,500. "
            "Higher deductibles generally lower your recurring premium, while lower deductibles "
            "reduce out-of-pocket exposure during a claim."
        ),
    },
    {
        "id": "FAQ-02",
        "category": "Claims",
        "question": "What is subrogation in insurance claims?",
        "answer": (
            "Subrogation is the legal right of your insurance company to pursue recovery from "
            "an at-fault third party (or their insurer) after your insurer pays your claim. "
            "For example, if another driver hits your car and your collision coverage pays for "
            "repairs immediately, your insurer may subrogate against the at-fault driver's "
            "insurer and refund all or part of your deductible once funds are recovered."
        ),
    },
    {
        "id": "FAQ-03",
        "category": "Billing",
        "question": "What is a grace period and what happens if my payment is overdue?",
        "answer": (
            "A grace period is a set window—typically 10 to 31 days after a premium due date, "
            "depending on state law and policy type—during which your policy remains active "
            "while an overdue payment is resolved. Paying the overdue balance before the grace "
            "period ends prevents a coverage lapse. If unpaid past the grace period, the policy "
            "may lapse or cancel and require reinstatement underwriting."
        ),
    },
    {
        "id": "FAQ-04",
        "category": "Auto",
        "question": "What is the difference between comprehensive and collision auto coverage?",
        "answer": (
            "Collision coverage pays to repair or replace your vehicle after an impact with "
            "another vehicle or stationary object (such as a guardrail or pole), regardless of "
            "fault. Comprehensive coverage pays for non-collision events beyond your control, "
            "including theft, vandalism, hail, fire, falling objects, flood, and hitting an "
            "animal. Each coverage carries its own deductible."
        ),
    },
    {
        "id": "FAQ-05",
        "category": "Auto",
        "question": "What does auto liability coverage pay for?",
        "answer": (
            "Auto liability insurance covers bodily injury and property damage that you legally "
            "cause to other people in an at-fault accident, including their medical expenses, "
            "lost wages, vehicle repairs, and your legal defense costs up to your policy limits. "
            "Liability does not cover damage to your own vehicle or your own injuries."
        ),
    },
    {
        "id": "FAQ-06",
        "category": "Auto",
        "question": "What is uninsured and underinsured motorist coverage?",
        "answer": (
            "Uninsured motorist (UM) coverage protects you and your passengers if you are hit "
            "by a driver who carries no insurance or flees a hit-and-run. Underinsured motorist "
            "(UIM) coverage steps in when the at-fault driver's liability limits are too low to "
            "cover your medical bills or property losses."
        ),
    },
    {
        "id": "FAQ-07",
        "category": "Auto",
        "question": "How does rental car reimbursement coverage work?",
        "answer": (
            "Rental car reimbursement is an optional auto endorsement that pays up to a daily "
            "and per-claim dollar limit (for example, $40/day up to $1,200) for a rental "
            "vehicle while your insured car is being repaired due to a covered collision or "
            "comprehensive claim. It does not apply to routine maintenance."
        ),
    },
    {
        "id": "FAQ-08",
        "category": "Auto",
        "question": "What is gap insurance for financed or leased vehicles?",
        "answer": (
            "Guaranteed Asset Protection (GAP) insurance covers the difference between your "
            "car's actual cash value (ACV) paid by your insurer after a total loss and the "
            "remaining balance owed on your auto loan or lease."
        ),
    },
    {
        "id": "FAQ-09",
        "category": "Life",
        "question": "What is the difference between term life and whole life insurance?",
        "answer": (
            "Term life insurance provides pure death-benefit protection for a fixed period "
            "(such as 10, 20, or 30 years) at significantly lower premiums, expiring with no "
            "cash value if you outlive the term. Whole life is permanent coverage designed to "
            "last your entire lifetime with level premiums and a tax-deferred cash value account "
            "that grows over time and can be borrowed against."
        ),
    },
    {
        "id": "FAQ-10",
        "category": "Life",
        "question": "What does life insurance generally cover and pay for?",
        "answer": (
            "Life insurance pays a tax-free death benefit lump sum to your named beneficiaries "
            "upon your passing while the policy is in force. Beneficiaries can use proceeds to "
            "replace lost household income, pay off a mortgage or debts, cover funeral expenses, "
            "fund children's education, or support estate planning."
        ),
    },
    {
        "id": "FAQ-11",
        "category": "Life",
        "question": "What are common life insurance riders and how do they work?",
        "answer": (
            "Riders are optional add-ons that customize a life policy. Common riders include "
            "Accelerated Death Benefit (allows early payout for terminal illness), Waiver of "
            "Premium (waives payments if you become totally disabled), Child Term Rider "
            "(covers eligible children), and Guaranteed Insurability (lets you increase "
            "coverage later without a new medical exam)."
        ),
    },
    {
        "id": "FAQ-12",
        "category": "Life",
        "question": "How do primary and contingent beneficiaries work?",
        "answer": (
            "Primary beneficiaries are first in line to receive life insurance proceeds and can "
            "split benefits by percentage. Contingent (secondary) beneficiaries receive the "
            "payout only if all primary beneficiaries have passed away or cannot be located. "
            "You should review beneficiary designations after major life events."
        ),
    },
    {
        "id": "FAQ-13",
        "category": "Life",
        "question": "What is the contestability period on a life insurance policy?",
        "answer": (
            "The contestability period is typically the first two years after a life policy is "
            "issued, during which the insurer may investigate and deny a claim or rescind "
            "coverage if material misrepresentation or fraud is discovered on the original "
            "application."
        ),
    },
    {
        "id": "FAQ-14",
        "category": "Claims",
        "question": "How do I file a new insurance claim and what documentation is needed?",
        "answer": (
            "To file a claim, report the incident promptly with your policy number, date and "
            "location of loss, photos or video of damage, police or incident report numbers "
            "(when applicable), witness contact details, and repair estimates or medical bills. "
            "An adjuster is then assigned to review coverage, verify damages, and issue payment."
        ),
    },
    {
        "id": "FAQ-15",
        "category": "Claims",
        "question": "How can I appeal a denied or underpaid insurance claim?",
        "answer": (
            "If you disagree with a claim denial or settlement valuation, request the written "
            "explanation referencing the specific policy clause, gather supporting evidence "
            "(independent repair estimates, medical necessity letters, photos), and submit a "
            "formal internal appeal within the timeframe stated in your letter. If unresolved, "
            "you may request appraisal, mediation, or external review through your state "
            "Department of Insurance."
        ),
    },
    {
        "id": "FAQ-16",
        "category": "Home",
        "question": "What is the difference between Actual Cash Value (ACV) and Replacement Cost Value (RCV)?",
        "answer": (
            "Actual Cash Value (ACV) pays the current depreciated value of damaged property "
            "based on age and wear. Replacement Cost Value (RCV) pays the full cost to repair "
            "or replace the item with new property of similar kind and quality without "
            "deducting for depreciation (often paying ACV first and releasing recoverable "
            "depreciation once repairs are completed)."
        ),
    },
    {
        "id": "FAQ-17",
        "category": "Home",
        "question": "What perils are excluded from standard homeowners insurance?",
        "answer": (
            "Standard homeowners policies typically exclude floods, earthquakes, earth movement "
            "(landslides/sinkholes), normal wear and tear, neglected maintenance, pest "
            "infestations, and sewer backup unless added via separate policies or endorsements "
            "such as NFIP flood insurance or an earthquake rider."
        ),
    },
    {
        "id": "FAQ-18",
        "category": "Underwriting",
        "question": "What is insurance underwriting and what factors affect my premium?",
        "answer": (
            "Underwriting is the risk-assessment process insurers use to decide eligibility, "
            "coverage terms, and pricing. Factors vary by line: auto considers driving history, "
            "vehicle safety, location, and mileage; home considers roof age, construction, "
            "rebuild cost, and regional catastrophe risk; life considers age, health history, "
            "and tobacco use."
        ),
    },
    {
        "id": "FAQ-19",
        "category": "Policy Management",
        "question": "What is a policy endorsement and when do I need one?",
        "answer": (
            "An endorsement (or rider) is a written amendment attached to an insurance policy "
            "that adds, removes, or modifies coverage, limits, vehicles, drivers, or named "
            "insureds mid-term. Common endorsements include scheduled personal property, water "
            "backup coverage, and adding a new vehicle or teen driver."
        ),
    },
    {
        "id": "FAQ-20",
        "category": "Health",
        "question": "How do copays, coinsurance, and out-of-pocket maximums work in health insurance?",
        "answer": (
            "A copay is a flat fee paid for a specific service (like $30 for a primary care "
            "visit). Coinsurance is the percentage of covered costs you share after meeting "
            "your deductible (for example, 20% you / 80% plan). Your out-of-pocket maximum "
            "caps total annual spending on covered in-network care; once reached, the plan "
            "pays 100% of covered in-network services for the rest of the plan year."
        ),
    },
    {
        "id": "FAQ-21",
        "category": "Health",
        "question": "What is prior authorization and why is in-network care cheaper?",
        "answer": (
            "Prior authorization (pre-authorization) is insurer approval required before "
            "certain non-emergency procedures, imaging (like MRIs), or specialty medications "
            "to confirm medical necessity. In-network providers have negotiated contracted "
            "rates with your insurer and cannot balance-bill you above the allowed amount."
        ),
    },
    {
        "id": "FAQ-22",
        "category": "Health",
        "question": "What is Coordination of Benefits (COB) when covered by two health plans?",
        "answer": (
            "Coordination of Benefits determines which health plan pays first (primary) and "
            "which pays remaining eligible costs (secondary) when you have dual coverage, "
            "ensuring combined reimbursements do not exceed 100% of the billed medical service."
        ),
    },
    {
        "id": "FAQ-23",
        "category": "Billing",
        "question": "How does billing frequency affect my insurance cost?",
        "answer": (
            "Policies can typically be billed monthly, quarterly, or annually. Paying annually "
            "or enrolling in autopay often eliminates installment fees and unlocks a paid-in-full "
            "discount compared to monthly billing."
        ),
    },
    {
        "id": "FAQ-24",
        "category": "Policy Management",
        "question": "How do policy cancellations and pro-rata refunds work?",
        "answer": (
            "If you cancel a policy mid-term, unused prepaid premium is generally refunded on "
            "a pro-rata basis (proportional to the remaining days in the policy term), though "
            "some states or carriers apply a short-rate cancellation fee. Always activate "
            "replacement coverage before cancelling to avoid a coverage gap."
        ),
    },
    {
        "id": "FAQ-25",
        "category": "Core Concepts",
        "question": "What is umbrella insurance and who should consider it?",
        "answer": (
            "Personal umbrella insurance provides extra liability protection (typically in "
            "$1 million increments) above the limits of your underlying auto and homeowners "
            "policies. It protects your savings, home equity, and future wages against major "
            "lawsuits and severe bodily injury claims."
        ),
    },
    {
        "id": "FAQ-26",
        "category": "Auto",
        "question": "What is an SR-22 filing and how do I get proof of insurance?",
        "answer": (
            "An SR-22 is a certificate of financial responsibility filed by your insurer with "
            "your state DMV to verify you carry at least the state minimum auto liability "
            "coverage after certain violations. Standard proof of insurance (ID cards) is "
            "available digitally or in print whenever your policy is active."
        ),
    },
    {
        "id": "FAQ-27",
        "category": "Core Concepts",
        "question": "How do no-claims bonuses and multi-policy bundling discounts work?",
        "answer": (
            "Insureds who remain claim-free and violation-free earn safe-driver or claim-free "
            "discounts over time. Bundling two or more policies (such as auto and home or life) "
            "with the same carrier typically saves 10% to 25% across combined premiums."
        ),
    },
    {
        "id": "FAQ-28",
        "category": "Compliance",
        "question": "How do I report suspected insurance fraud or escalate a complaint?",
        "answer": (
            "Suspected unauthorized charges, identity theft, or staged claims should be "
            "escalated immediately to a human support supervisor and the Special Investigations "
            "Unit (SIU). You always have the right to request a live human representative for "
            "complex disputes, billing errors, or formal complaints."
        ),
    },
]


class InsuranceFAQRetriever:
    """Offline TF-IDF cosine similarity FAQ retriever with optional ChromaDB support."""

    def __init__(
        self,
        faqs: Optional[List[Dict[str, str]]] = None,
        use_chromadb: bool = False,
        chroma_db_path: Optional[str | Path] = None,
        collection_name: str = "insurance_FAQ_collection",
    ) -> None:
        self.faqs: List[Dict[str, str]] = list(faqs) if faqs is not None else list(INSURANCE_FAQS)
        self.backend: str = "tfidf"
        self._chroma_collection: Any = None

        # Always build the fast offline TF-IDF index
        corpus = [
            f"{item['category']} {item['question']} {item['answer']}"
            for item in self.faqs
        ]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(corpus) if corpus else None

        if use_chromadb:
            self._init_chromadb(chroma_db_path or Path("data/chroma_db"), collection_name)

    def _init_chromadb(self, chroma_db_path: str | Path, collection_name: str) -> None:
        """Optionally initialize ChromaDB with safe upsert, falling back to TF-IDF on error."""
        try:
            import chromadb  # type: ignore

            path = Path(chroma_db_path)
            path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(path))
            collection = client.get_or_create_collection(name=collection_name)

            # Idempotent upsert prevents duplicate-ID errors on re-run
            collection.upsert(
                ids=[item["id"] for item in self.faqs],
                documents=[
                    f"Question: {item['question']}\nAnswer: {item['answer']}"
                    for item in self.faqs
                ],
                metadatas=[
                    {
                        "id": item["id"],
                        "category": item["category"],
                        "question": item["question"],
                        "answer": item["answer"],
                    }
                    for item in self.faqs
                ],
            )
            self._chroma_collection = collection
            self.backend = "chromadb"
        except Exception:
            self._chroma_collection = None
            self.backend = "tfidf"

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Return top-k relevant insurance FAQs ranked by similarity score."""
        cleaned = (query or "").strip()
        if not cleaned or not self.faqs:
            return []

        k = max(1, min(top_k, len(self.faqs)))

        if self.backend == "chromadb" and self._chroma_collection is not None:
            try:
                res = self._chroma_collection.query(
                    query_texts=[cleaned],
                    n_results=k,
                    include=["metadatas", "distances"],
                )
                metadatas = (res.get("metadatas") or [[]])[0]
                distances = (res.get("distances") or [[]])[0]
                results = []
                for meta, dist in zip(metadatas, distances):
                    score = round(1.0 / (1.0 + float(dist)), 4)
                    results.append(
                        {
                            "id": meta.get("id", ""),
                            "category": meta.get("category", "General"),
                            "question": meta.get("question", ""),
                            "answer": meta.get("answer", ""),
                            "score": score,
                            "backend": "chromadb",
                        }
                    )
                return results
            except Exception:
                pass

        # Fast offline TF-IDF cosine similarity retrieval
        query_vec = self._vectorizer.transform([cleaned])
        similarities = cosine_similarity(query_vec, self._matrix).ravel()
        top_indices = np.argsort(similarities)[::-1][:k]

        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            item = self.faqs[int(idx)]
            results.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "question": item["question"],
                    "answer": item["answer"],
                    "score": round(float(similarities[int(idx)]), 4),
                    "backend": "tfidf",
                }
            )
        return results
