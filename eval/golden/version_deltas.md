# Version deltas: k8s 1.24 vs 1.31

## Removed APIs (refusal tests on 1.31 corpus)
- PodSecurityPolicy (policy/v1beta1) — removed in 1.25
- kube-scheduler-config v1beta2, v1beta3
- kubeadm-config v1beta2
- flow-schema v1beta2, priority-level-configuration v1beta2
- horizontal-pod-autoscaler v2beta2
- kubelet-credentialprovider v1alpha1, v1beta1

## Tombstone pages (present in both, content differs entirely)
- concepts/security/pod-security-policy.md
- reference/glossary/pod-security-policy.md
Naive RAG will answer "how do I configure a PSP" from these. Correct answer:
removed in 1.25, use Pod Security Admission.

## Same string, different meaning
networking.k8s.io/v1beta1
- 1.24: Ingress, heading for removal
- 1.31: NEW resources — IPAddress, ServiceCIDR
Retrieval on the string alone conflates two unrelated things.
