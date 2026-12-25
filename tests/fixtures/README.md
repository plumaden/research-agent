# JS-signed fixtures

Copies of payments signed by [`@plumaden/x402-fetch`](https://github.com/plumaden/x402-fetch)
0.1.0 (unchanged up to 0.3.0). `test_x402.py` checks that `x402.py` signs the same challenges
byte-for-byte, so the Python port and the JS client cannot drift apart.

| File here | Source in `plumaden/x402-fetch` | Written by |
| --- | --- | --- |
| `js-signed-payment.json` | `test/fixtures/signed-payment.json` | `test/write-fixture.js` |
| `js-nonascii-payment.json` | `test/fixtures/nonascii-payment.json` | `test/write-nonascii-fixture.js` |

After a signing change in `x402-fetch`, copy the regenerated files here and
update the version above.
