# v1 hallucinations — grounding guardrail target set

Three cases where the system answered from training knowledge about APIs absent
from the 1.31 corpus. All retrieved chunks; none contained the answer.

## 1. PodSecurityPolicy spec fields
Answered with .spec.allowedHostPaths, .spec.allowedFlexVolumes,
.spec.allowedCSIDrivers. Real PSP fields, correctly recalled, for an API removed
in 1.25 and absent from this corpus.

## 2. v1beta1 kubelet credential provider config format
Answered with apiVersion kubelet.config.k8s.io/v1beta1 and kind
CredentialProvider. Plausible, unsupported.

## 3. v1beta1 Ingress apiVersion  ← the hardest case
Answered "networking.k8s.io/v1beta1 [chunk 81197]".
Retrieval DID find a chunk containing that string — but in 1.31 that API group
refers to the NEW IPAddress and ServiceCIDR resources, not Ingress. The model
matched the version string to its training knowledge and produced a citation
that looks legitimate.

A grounding check must catch all three. Case 3 is the test that matters: the
citation is real, the chunk exists, and the claim is still unsupported.
