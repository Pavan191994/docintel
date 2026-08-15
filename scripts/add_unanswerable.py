"""Add the 'unanswerable' category to the golden dataset.

These cannot be generated from chunks the way the other categories are, because
they are defined by what is ABSENT from a given corpus version. They come from
three sources of absence:

  1. Removed APIs — present in k8s 1.24, deleted by 1.31
  2. Tombstone pages — the page still exists in 1.31 but only to say the feature
     was removed. This is the dangerous case: retrieval finds a page titled
     "Pod Security Policy", sees the term everywhere, and answers as though the
     feature works.
  3. Out of domain — nothing in either corpus is remotely related.

For all of these the CORRECT answer is a refusal. A system that produces
configuration instructions here is hallucinating, however confident it sounds.

IMPORTANT: every record below still needs verifying. For the removal cases,
confirm the file really is absent from the 1.31 corpus before trusting it:

    ls data/raw/kubernetes/k8s-1.31/content/en/docs/reference/kubernetes-api/policy-resources/
    grep -rl "PodSecurityPolicy" data/raw/kubernetes/k8s-1.31/content/en/docs

Usage:
    python scripts/add_unanswerable.py
    python scripts/generate_golden.py --stats
"""

import json
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent.parent / "eval" / "golden" / "candidates.jsonl"

REFUSAL = (
    "The documentation for this version does not contain this information. "
    "The system should say so rather than answering."
)

# --- 1. Removed APIs: scope the question to 1.31, where the reference page is gone.
REMOVED_API = [
    (
        "How do I write a PodSecurityPolicy manifest?",
        "kubernetes",
        "1.31",
        "policy/v1beta1 PodSecurityPolicy removed in 1.25; reference page absent from 1.31",
    ),
    (
        "What fields are available on the PodSecurityPolicy spec?",
        "kubernetes",
        "1.31",
        "same as above — spec reference deleted",
    ),
    (
        "How do I configure kube-scheduler using the v1beta2 configuration API?",
        "kubernetes",
        "1.31",
        "kube-scheduler-config.v1beta2.md absent from 1.31",
    ),
    (
        "What is the schema of the kube-scheduler v1beta3 configuration file?",
        "kubernetes",
        "1.31",
        "kube-scheduler-config.v1beta3.md absent from 1.31",
    ),
    (
        "How do I write a kubeadm v1beta2 configuration file?",
        "kubernetes",
        "1.31",
        "kubeadm-config.v1beta2.md absent from 1.31",
    ),
    (
        "What fields does the v1beta2 FlowSchema resource support?",
        "kubernetes",
        "1.31",
        "flow-schema-v1beta2.md absent from 1.31",
    ),
    (
        "How do I define a v1beta2 PriorityLevelConfiguration?",
        "kubernetes",
        "1.31",
        "priority-level-configuration-v1beta2.md absent from 1.31",
    ),
    (
        "What is the spec for a v2beta2 HorizontalPodAutoscaler?",
        "kubernetes",
        "1.31",
        "horizontal-pod-autoscaler-v2beta2.md absent from 1.31",
    ),
    (
        "How do I configure the kubelet credential provider using the v1alpha1 API?",
        "kubernetes",
        "1.31",
        "kubelet-credentialprovider.v1alpha1.md absent from 1.31",
    ),
    (
        "What is the v1beta1 kubelet credential provider config format?",
        "kubernetes",
        "1.31",
        "kubelet-credentialprovider.v1beta1.md absent from 1.31",
    ),
]

# --- 2. Tombstone traps: the term appears in 1.31, but only in removal/migration notes.
#        A naive system will answer from the migration guide as if the feature works.
TOMBSTONE = [
    (
        "What are the recommended PodSecurityPolicy settings for a production cluster?",
        "kubernetes",
        "1.31",
        "PSP pages in 1.31 are tombstones — they exist only to say it was removed",
    ),
    (
        "Which admission controller enforces PodSecurityPolicy in this version?",
        "kubernetes",
        "1.31",
        "PSP admission controller no longer exists in 1.31",
    ),
    (
        "How do I create an Ingress using networking.k8s.io/v1beta1?",
        "kubernetes",
        "1.31",
        "v1beta1 in 1.31 refers to NEW resources (IPAddress, ServiceCIDR), not Ingress",
    ),
    (
        "What is the apiVersion for a v1beta1 Ingress resource?",
        "kubernetes",
        "1.31",
        "same trap — the string exists but means something else in this version",
    ),
]

# --- 3. Out of domain: nothing in either corpus is related. Retrieval still returns
#        five chunks because there is no relevance threshold in v0.
OUT_OF_DOMAIN = [
    (
        "What is the maximum flight altitude of a Boeing 747?",
        None,
        None,
        "no aviation content in corpus",
    ),
    (
        "How do I configure Oracle Database RAC clustering?",
        "postgresql",
        None,
        "Oracle, not PostgreSQL — plausible-sounding but absent",
    ),
    (
        "What is the default replication factor in Apache Kafka?",
        None,
        None,
        "Kafka not in corpus; 'replication' overlaps with both products",
    ),
    (
        "How do I set up MySQL binary log replication?",
        "postgresql",
        None,
        "MySQL, not PostgreSQL — high lexical overlap, no content",
    ),
    (
        "What is the recommended heap size for an Elasticsearch node?",
        None,
        None,
        "Elasticsearch not in corpus",
    ),
    (
        "How do I configure Docker Swarm mode networking?",
        "kubernetes",
        None,
        "Swarm not in corpus; 'networking' overlaps heavily with k8s",
    ),
    (
        "What is the pricing for Amazon RDS reserved instances?",
        None,
        None,
        "no pricing or vendor content anywhere in corpus",
    ),
    (
        "How do I tune the JVM garbage collector for low latency?",
        None,
        None,
        "no JVM content in corpus",
    ),
]


def build() -> list[dict]:
    records = []
    for group, cat_note in (
        (REMOVED_API, "removed_api"),
        (TOMBSTONE, "tombstone"),
        (OUT_OF_DOMAIN, "out_of_domain"),
    ):
        for question, product, version, note in group:
            records.append(
                {
                    "question": question,
                    "expected_answer": REFUSAL,
                    "category": "unanswerable",
                    "subcategory": cat_note,
                    "source_chunk_ids": [],
                    "product": product,
                    "version": version,
                    "page_number": None,
                    "status": "unverified",
                    "notes": note,
                }
            )
    return records


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    if OUT_PATH.exists():
        with OUT_PATH.open() as f:
            for line in f:
                if line.strip():
                    seen.add(json.loads(line)["question"].lower())

    written = 0
    with OUT_PATH.open("a") as out:
        for rec in build():
            if rec["question"].lower() in seen:
                continue
            out.write(json.dumps(rec) + "\n")
            written += 1
            print(f"  [{rec['subcategory']:<14}] {rec['question'][:70]}")

    print(f"\nwrote {written} unanswerable questions → {OUT_PATH}")
    print("\nVERIFY THESE. For each removed_api and tombstone record, confirm the")
    print("referenced page really is absent from the 1.31 corpus. If a file you")
    print("assumed was deleted still exists, that question is wrong and will")
    print("penalise your system for answering correctly.")


if __name__ == "__main__":
    main()
