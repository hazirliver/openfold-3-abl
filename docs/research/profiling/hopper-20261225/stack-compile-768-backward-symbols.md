# Unclassified kernels in the final 250 ms of backward

Job 9359, rank 0, updates 233–237. The original other family ran alone for 97.584 ms in the last 250 ms and 256.586 ms across the full backward device interval, averaged over five updates. Each tail ends with the last GPU activity issued during the backward host range.

Rows are ranked by final exclusive time across launch shapes. A call counts if its GPU interval intersects the window. Exclusive time counts only the portion running alone inside the window.

| Symbol ID | Library hint | Operation hint | Shapes | Final calls/update | Final ms/update | Full ms/update |
|---|---|---|---:|---:|---:|---:|
| `b45b39d56851949e` | TPF | attention | 2 | 56.2 | 70.685 | 81.169 |
| `8f3233a73565b809` | TPF | triangle | 1 | 8.0 | 13.200 | 26.478 |
| `61521ea5d6ac4cf1` | unknown | unknown | 1 | 14.6 | 3.874 | 49.724 |
| `c5c61ff03823618b` | unknown | unknown | 1 | 14.6 | 2.821 | 27.191 |
| `ffe3f9266f124666` | unknown | unknown | 2 | 14.6 | 2.570 | 39.105 |
| `255908e7f22853ad` | unknown | unknown | 1 | 14.6 | 1.614 | 15.832 |
| `56904261e9dd65e0` | TPF | unknown | 1 | 8.0 | 1.330 | 2.660 |
| `6e1e1aad6b02d727` | unknown | unknown | 1 | 29.2 | 1.103 | 9.005 |
| `6a8b6501133abf1f` | unknown | unknown | 1 | 14.6 | 0.387 | 3.468 |
| `481fe4ce7717fcba` | unknown | unknown | 1 | 0.0 | 0.000 | 1.718 |
| `181f347e916d10e0` | unknown | unknown | 5 | 0.0 | 0.000 | 0.173 |
| `4b090a5156b3a86a` | PyTorch | ordering | 5 | 0.0 | 0.000 | 0.042 |
| `b3b70428e46bda3b` | PyTorch | scan | 2 | 0.0 | 0.000 | 0.010 |
| `4999262c7eecb1e0` | PyTorch | ordering | 1 | 0.0 | 0.000 | 0.004 |
| `fb5ca83411a21c03` | NVIDIA | scan | 2 | 0.0 | 0.000 | 0.003 |
| `c34586e90dfb59d1` | NVIDIA | scan | 1 | 0.0 | 0.000 | 0.002 |
| Remaining 2 | — | — | 2 | 0.0 | 0.000 | 0.003 |

## Leading launch shapes per symbol

| Symbol ID | Grid | Block | Final ms/update | Full ms/update |
|---|---|---|---:|---:|
| `b45b39d56851949e` | 12×4×56 | 256×1×1 | 61.373 | 70.665 |
| `b45b39d56851949e` | 12×4×24 | 256×1×1 | 9.312 | 10.503 |
| `8f3233a73565b809` | 12×4×768 | 128×1×1 | 13.200 | 26.478 |
| `61521ea5d6ac4cf1` | 18432×1×1 | 256×1×1 | 3.874 | 49.724 |
| `c5c61ff03823618b` | 73728×1×1 | 256×1×1 | 2.821 | 27.191 |
| `ffe3f9266f124666` | 147456×1×1 | 256×1×1 | 2.570 | 2.820 |
| `ffe3f9266f124666` | 294912×1×1 | 256×1×1 | 0.000 | 36.285 |
| `255908e7f22853ad` | 1×1844×1 | 128×1×1 | 1.614 | 15.832 |
| `56904261e9dd65e0` | 36864×1×1 | 128×1×1 | 1.330 | 2.660 |
| `6e1e1aad6b02d727` | 1×1×1 | 128×1×1 | 1.103 | 9.005 |
| `6a8b6501133abf1f` | 1×64×1 | 128×1×1 | 0.387 | 3.468 |
| `481fe4ce7717fcba` | 4×768×48 | 128×1×1 | 0.000 | 1.718 |
| `181f347e916d10e0` | 349184×1×1 | 32×4×1 | 0.000 | 0.074 |
| `181f347e916d10e0` | 188416×1×1 | 32×4×1 | 0.000 | 0.033 |
| `181f347e916d10e0` | 136192×1×1 | 32×4×1 | 0.000 | 0.027 |
| `181f347e916d10e0` | 98304×1×1 | 32×4×1 | 0.000 | 0.023 |
| `4b090a5156b3a86a` | 304×1×1 | 384×1×1 | 0.000 | 0.013 |
| `4b090a5156b3a86a` | 164×1×1 | 384×1×1 | 0.000 | 0.009 |
| `4b090a5156b3a86a` | 119×1×1 | 384×1×1 | 0.000 | 0.007 |
| `4b090a5156b3a86a` | 86×1×1 | 384×1×1 | 0.000 | 0.006 |
| `b3b70428e46bda3b` | 986×1×1 | 128×1×1 | 0.000 | 0.007 |
| `b3b70428e46bda3b` | 40×1×1 | 128×1×1 | 0.000 | 0.003 |
| `4999262c7eecb1e0` | 924×1×1 | 128×1×1 | 0.000 | 0.004 |
| `fb5ca83411a21c03` | 1×1×1 | 128×1×1 | 0.000 | 0.002 |
| `fb5ca83411a21c03` | 8×1×1 | 128×1×1 | 0.000 | 0.001 |
| `c34586e90dfb59d1` | 1×1×1 | 128×1×1 | 0.000 | 0.002 |

IDs are 16 hexadecimal digits of the SHA-256 of each demangled symbol. Hints use fixed categories and can reflect template arguments. They establish neither an exact operation nor the availability of independent work on another GPU.
