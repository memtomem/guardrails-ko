# Security policy

## Supported versions

The latest 1.x release gets security fixes. Older releases do not.

## Reporting

Report vulnerabilities privately through GitHub's "Report a vulnerability" button on the Security tab, not in a public issue. Do not include real personal data.

These are vulnerabilities:

- input that makes a check hang or crash (anything slower than linear in the text length);
- a way to use `/v1/check`, `/v1/check/batch` or `/metrics`, or to make the server read a request body, without the API key it was given;
- personal data that a detector found appearing in this library's logs, `repr`, exceptions or default `to_dict()` output;
- text released unmasked by `StreamGuard` that `KoreanGuard.check` would have masked, or text it released from a blocking finding onward (what came before may already be out, as documented);
- a way to make `restore` insert a value the caller did not mask.

A new phrasing that evades detection is an ordinary bug: open an issue with the text.

## What this library does not do

It lowers risk; it does not make an LLM application safe on its own. Keep the model's privileges minimal and treat its output as untrusted.
