# Security policy

## Reporting

Report vulnerabilities privately through GitHub's "Report a vulnerability" button on the Security tab, not in a public issue. Do not include real personal data.

These are vulnerabilities:

- input that makes a check hang or crash (anything slower than linear in the text length);
- personal data that a detector found appearing in this library's logs, `repr`, exceptions or default `to_dict()` output;
- text released by `StreamGuard` that `KoreanGuard.check` would have masked or blocked;
- a way to make `restore` insert a value the caller did not mask.

A new phrasing that evades detection is an ordinary bug: open an issue with the text.

## What this library does not do

It lowers risk; it does not make an LLM application safe on its own. Keep the model's privileges minimal and treat its output as untrusted.
