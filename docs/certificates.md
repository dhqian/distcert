# The Distcert certificate language

This document specifies the certificate language in which Distcert proves lower bounds on the minimum distance of a CSS quantum code: the proof rules and why they are sound, the binary format of certificates and certificate streams, how the checker verifies a stream, how the bounds proved for the two sectors combine into a bound on the distance of the code, and the X↔Z duality that lets a bound proved for one sector serve for both.

Three roles appear throughout. The *search* is the prover: for each sector (X and Z) it writes one certificate stream, and a stream may consist of several certificates in a row (section 8). The *checker* (`distcert.verify`) checks each stream; `compute_distance` and `lower_bound` run it after the search, and `distcert.verify_certificates` runs it on saved streams. The *caller* is Distcert's interface: it verifies a declared duality and combines the bounds of the two sectors (sections 9 and 11). The checker is implemented from this specification alone and neither reads nor calls the search code: if it accepts a certificate, the bound holds, whatever algorithm the search used to produce it.

A certificate proves, level by level, that there is no nontrivial logical operator of weight ≤ W; the proof of each level is a search tree. The rules fall into three groups:

- **branching**: on an odd check or a region (SPLIT_CHECK), on a single qubit (SPLIT_QUBIT), on symmetry orbits (SPLIT_SYM), on logical classes (SPLIT_CLASS), on short Tanner cycles (SPLIT_CYCLE);
- **closure**: packing and fractional packing (CLOSE_PACK, CLOSE_LP), linear algebra (CLOSE_LIN, CLOSE_ENUM), lightening by a stabilizer (CLOSE_STAB), a zero-syndrome subset (CLOSE_SUBSET), short-tail completion (CLOSE_TAIL), trellis dynamic programming (CLOSE_DP), projection onto a small code (CLOSE_PROJ), short cycles (CLOSE_CYCLE);
- **automatic closure**: four cases that the checker decides by itself and that need no record.

## 1. Setting

An instance is (Hx, Hz, sector). Sector X: the check matrix is H = Hz (m rows) and the stabilizer matrix is G = Hx; for sector Z the two are swapped. Qubits are numbered 0..n−1; a vector and its support are identified.

- Nontrivial logical operator: H v = 0 and v ∉ rowspace(G).
- Distance d of the sector: the minimum weight of a nontrivial logical operator.
- The instance must satisfy H Gᵀ = 0 (the CSS condition); the checker verifies this on construction and rejects the instance otherwise. Hence rowspace(G) ⊆ ker H.
- Proposition P(W) of level W: there is no nontrivial logical operator of weight ≤ W, i.e. d ≥ W + 1.

Let M_W be the set of lightest nontrivial logical operators of weight ≤ W: if d ≤ W, it is the set of all nontrivial logical operators of weight d; otherwise it is empty. P(W) is equivalent to M_W = ∅.

**Even-weight rounding.** The checker determines by itself whether the all-ones vector lies in rowspace(H); if it does, every vector in ker H has even weight, and P(W) for an even W gives d ≥ W + 2.

**Odd-weight rounding.** Let k = n − rank H − rank G. If k = 1, every row of G has even weight, and the all-ones vector is not in rowspace(H), then every nontrivial logical operator has odd weight, and P(W) for an odd W gives d ≥ W + 2. The checker determines these three conditions by itself.
Proof: the weight parity ⟨1, v⟩ is a linear function on ker H that vanishes on rowspace(G) (the rows of G are even), so it is a linear function on the quotient space ker H / rowspace(G); for k = 1 the quotient has only one nonzero class. The all-ones vector is not in rowspace(H) = (ker H)^⊥, so ker H contains an odd-weight vector; that vector is not in rowspace(G), so it belongs to the nonzero class. Hence the function equals 1 on the nonzero class: every nontrivial logical has odd weight. (For k ≥ 2 a nonzero linear function on the quotient always vanishes on some nonzero element, so the argument does not apply.)

## 2. Nodes

A node of the search tree is N = (In, Out): In and Out are disjoint sets of qubits, F = the remaining qubits (free), w = |In|, σ = H·In (computed with the original rows of H only; σ = 0 means that every original row is satisfied). The node covers the set

    C(N) = { v ∈ M_W : In ⊆ v, v ∩ Out = ∅ }.

The root is (∅, ∅), and C(root) = M_W. Proving P(W) means proving C(root) = ∅: every node of the tree is either closed directly by a **closure rule**, which shows C(N) = ∅, or expanded by a **branching rule** into a number of children, with the guarantee "C(N) ≠ ∅ ⇒ C ≠ ∅ for some child". When all leaves are closed, induction from the bottom up gives C(root) = ∅.

**Lemma (irreducibility, Dumer–Kovalev–Pryadko).** Let v ∈ M_W and let u be a nonempty proper subset of v. Then H u ≠ 0.
Proof: if H u = 0, then u and v + u both lie in ker H and are both lighter than v; v = u + (v + u) is not in rowspace(G), so at least one of u and v + u is a nontrivial logical, contradicting the minimality of v. ∎

**Canonical vector.** Two vectors are compared by ORDER (section 6): starting from the highest-priority qubit, at the first qubit where they differ, the one that has a 1 is the larger. If d ≤ W, let v* be the largest nontrivial logical of weight d; otherwise v* does not exist. What the checker actually proves is that M*_W = {v*} (empty if d > W) is empty, with the node cover C*(N) = { v ∈ M*_W : In ⊆ v, v ∩ Out = ∅ }; P(W) is still equivalent to M*_W = ∅.
The correctness of each rule below is written for C(N): a closure rule shows C(N) = ∅, and C*(N) ⊆ C(N); the covers of the children of SPLIT_CHECK, SPLIT_CHECK_ORD, SPLIT_QUBIT and SPLIT_CLASS partition the cover of the parent, so if v* is in the parent, it is in some child. Only SPLIT_SYM, SPLIT_CYCLE and the equality case of CLOSE_STAB need a separate argument for v* (given with each rule).

**Contexts.** Some branching records attach a context to the subtrees of their children. Every node in such a subtree inherits the context, and the context ends with the subtree:

- **class context j** (the j-th subtree of SPLIT_CLASS): the cover of the node gets the extra conditions ⟨ℓ_j, v⟩ = 1 and ⟨ℓ_i, v⟩ = 0 for all i < j (the ℓ_i are the logical class rows of the header, section 6);
- **cycle-length context γ** (the subtrees of SPLIT_CYCLE): the cover of the node gets the extra condition γ(v) ≥ γ, where γ(v) is the smallest size of a cycle set contained in v (section 5);
- **non-canonical subtree** (the subtrees of a SPLIT_CYCLE that uses symmetries): such a subtree covers the image of an element of M_W under a code automorphism, not necessarily v* itself, so the equality case of CLOSE_STAB is not allowed in it.

Apart from this, the definition of a node and the automatic closures of section 4 are unchanged.

## 3. Checks, regions and class terms

A "check c" in the rules may be an original row of H (index 0..m−1) or an **extra check** declared in the header (index m..m+e−1). An extra check is given as a set of distinct original row indices; its vector is the sum of those rows and lies in rowspace(H), so every vector in ker H satisfies it.

For a node N and a check c: σ_c = ⟨c, In⟩ (mod 2), and free(c) = supp(c) ∩ F.

**Fact A.** If σ_c = 1, then every v ∈ C(N) contains an odd number (≥ 1) of qubits of free(c).
Proof: ⟨c, v⟩ = 0 and ⟨c, In⟩ = 1, so v \ In meets supp(c) in an odd number of qubits; and v \ In ⊆ F. ∎

**Regions** (indices m+e..m+e+R−1, following the extra checks): a region is a set U of qubits declared in the header (1 ≤ |U| ≤ n); F_U is its complement. When reading the header, the checker verifies

    |F_U| − rank(H[:, F_U]) = rank(G) − rank(G[:, U])

The left side is the dimension of K = {x ∈ ker H : supp x ⊆ F_U}; the right side is the dimension of S = {g ∈ rowspace(G) : supp g ⊆ F_U} (the restriction of the row space of G to U is a linear surjection whose kernel is S). S ⊆ K (the rows of G lie in ker H), and equal dimensions mean K = S: every vector of ker H supported on F_U is a stabilizer, so there is no nontrivial logical supported on F_U. Hence **every nontrivial logical meets U**. A region U is *unhit* at a node N if In ∩ U = ∅; free(U) = U ∩ F.

**Fact B.** If U is an unhit region, then every v ∈ C(N) contains at least one qubit of free(U).
Proof: v is a nontrivial logical, so v ∩ U ≠ ∅; In ∩ U = ∅ and v ∩ Out = ∅, so v ∩ U ⊆ (v \ In) ∩ U ⊆ free(U). ∎

**Class terms** (indices following the regions: m+e+R..m+e+R+s−1): a class term is a vector f declared in the header together with a class index cls(f) ∈ 1..r; the checker verifies f + ℓ_cls(f) ∈ rowspace(H). At a node N in class context j, if cls(f) ≤ j, the **target parity** of f is τ_f = [cls(f) = j]; if cls(f) > j, or if there is no class context, f cannot be used. f is **odd** at N if ⟨f, In⟩ ≠ τ_f.

**Fact D.** If the class term f is odd at N, then every v ∈ C(N) contains an odd number (≥ 1) of qubits of free(f) = f ∩ F.
Proof: f + ℓ_cls(f) ∈ rowspace(H) and v ∈ ker H, so ⟨f, v⟩ = ⟨ℓ_cls(f), v⟩ = τ_f (by the conditions of the class context). ⟨f, v⟩ = ⟨f, In⟩ + ⟨f, v ∩ F⟩, so ⟨f, v ∩ F⟩ = 1. ∎

Facts A, B and D all conclude that "v has at least one qubit in some set free(t)". Below, odd checks (checks with σ_c = 1), unhit regions and odd class terms are together called **terms** t. SPLIT_CHECK, SPLIT_CHECK_ORD, CLOSE_PACK and CLOSE_LP (section 5) may use any term: their correctness proofs use only "at least one". CLOSE_TAIL uses only genuine odd checks. A region meets every nontrivial logical, and in particular v*. Which kinds of term a certificate may use depends on its header's version (see the table in section 8).

## 4. Automatic closures (no record)

On entering each node, the checker tests the four conditions below in turn; if any of them holds, the node is closed and **no record** for it appears in the certificate. The search must skip these nodes under exactly the same conditions; otherwise the record stream falls out of step and is rejected.

| Rule | Condition | Conclusion and reason |
|---|---|---|
| R1 | w > W | Closed: the elements of C(N) have weight ≤ W |
| R2 | σ = 0 and w > 0 | If In ∈ rowspace(G), closed: for v ∈ C(N), if v = In then v is a stabilizer, and if v ⊋ In then In is a nonempty proper subset of v with zero syndrome, contradicting the lemma. If In ∉ rowspace(G), In is a nontrivial logical of weight ≤ W: **the level fails** (counterexample); the checker reports this witness, and the next record must be ABORT |
| R3 | σ = 0, w = 0 and F = ∅ | Closed: the only candidate is the zero vector |
| R4 | σ ≠ 0 and w = W | Closed: v ≠ In, so v needs at least one more qubit and has weight > W |

A node that meets none of the four conditions is an **open node**. An open node has σ ≠ 0 or In = ∅; in either case every v ∈ C(N) meets F.

## 5. Records (at open nodes)

Every open node corresponds to exactly one record. A branching record is followed by the records of the subtrees of its children, one child after another (depth-first, pre-order). Which records a certificate may use depends on its header's version (see the table in section 8).

### Branching rules

**SPLIT_CHECK c** — Requires c to be a term (section 3; for a region, free(c) means free(U), for a class term f ∩ F). Sort free(c) by priority (ORDER, section 6) as a_1..a_k; child i = (In + a_i, Out + {a_1..a_{i−1}}), i = 1..k. If k = 0 there are no children, and the node is closed.
Correctness: by Fact A, B or D, v ∈ C(N) contains some qubit of free(c); for the highest-priority such qubit a_i, v ∈ C(child i).

**SPLIT_CHECK_ORD c k a_1..a_k** — As above, but the order is given in the record; a_1..a_k must be exactly a permutation of free(c).

**SPLIT_QUBIT q** — Requires q ∈ F. The children are (In + q, Out) and (In, Out + q), in this order. Correctness is obvious.

**SPLIT_SYM t g_1..g_t** — The g_i are indices of symmetries declared in the header (t may be 0). Requires every g_i to map In onto In and Out onto Out (as sets); in a class context every g_i must preserve classes, and in a cycle-length context every g_i must permute rows (section 6). The checker computes the orbits of ⟨g_1..g_t⟩ on F, orders them as O_1..O_r by their highest-priority members, and takes that member as the representative ρ_j of O_j. Child j = (In + ρ_j, Out ∪ O_1 ∪ … ∪ O_{j−1}). For t = 0 every orbit is a single qubit, i.e. the free qubits are enumerated one at a time in priority order.
Correctness: at an open node, v ∈ C(N) meets F; take the smallest j with v ∩ O_j ≠ ∅, a qubit q ∈ v ∩ O_j, and π in the group with π(q) = ρ_j. π is an automorphism of the code, so π(v) ∈ M_W; π fixes In, Out and every orbit, so In ⊆ π(v), π(v) ∩ Out = ∅, ρ_j ∈ π(v), and π(v) ∩ O_i = π(v ∩ O_i) = ∅ for i < j. Hence π(v) ∈ C(child j).
In a class context, π preserves classes, so ⟨ℓ_i, π(v)⟩ = ⟨π⁻¹(ℓ_i), v⟩ = ⟨ℓ_i, v⟩ (π⁻¹(ℓ_i) + ℓ_i ∈ rowspace(H), which is orthogonal to v ∈ ker H), and π(v) satisfies the same class conditions; in a cycle-length context, π permutes rows and maps cycle sets to cycle sets of the same size, so γ(π(v)) = γ(v).
v*: if v* itself contains ρ_j, then v* ∈ C*(child j). Otherwise take q and π as above; π(v*) is also a nontrivial logical of weight d. Compare π(v*) with v*: a qubit of higher priority than ρ_j is either in In or Out (where the two vectors agree) or free; a free one belongs to some O_i; if i > j, the members of O_i rank below the highest-priority member of O_i and hence below ρ_j, and if i = j, it ranks below ρ_j; so i < j, and both vectors are 0 there. Hence the first position where they differ is ρ_j, where π(v*) is 1, so π(v*) is larger than v*, contradicting the definition of v*.

**SPLIT_CLASS** (no arguments) — Requires logical class rows in the header (r ≥ 1) and a node that is not in a class context. Children j = 1..r have the same (In, Out) as the parent and enter class context j.
Correctness: let v ∈ C(N). v is a nontrivial logical; if ⟨ℓ_i, v⟩ = 0 for every i, then v is orthogonal to span(rows of H ∪ {ℓ_i}) ⊇ ker G, so v ∈ (ker G)^⊥ = rowspace(G), a contradiction. For the smallest j with ⟨ℓ_j, v⟩ = 1, v belongs to the cover of child j and of no other child. This is a partition, so the same holds for v*.

**Cycle sets.** A **cycle set** on the original rows of H is a set of qubits T = {q_1..q_l} (l ≥ 2, all distinct) for which there are original rows c_1..c_l with q_i, q_{i+1} ∈ c_i (indices modulo l) and c_{i−1} ≠ c_i for every i (l = 2: two qubits that both lie in two different rows). γ(u) denotes the smallest size of a cycle set contained in the vector u (∞ if there is none).

**Lemma F (Moore bound).** Let n0(δ, 2r+1) = 1 + δ·Σ_{i<r} (δ−1)^i and n0(δ, 2r) = 2·Σ_{i<r} (δ−1)^i: a simple graph with minimum degree ≥ δ and girth ≥ g has at least n0(δ, g) vertices (for odd girth take the ball of radius r around a vertex, for even girth the union of the balls of radius r−1 around the two ends of an edge; both are trees). Suppose that every qubit of F has column weight (the number of original rows containing it) ≥ δ ≥ 3, that l_max ≥ 3, and that v ∈ ker H is nonzero with v ⊆ F and |v| < n0(δ, l_max + 1). Then v contains a cycle set of size ≤ l_max.
Proof: for every original row c, |v ∩ c| is even; pair up the qubits of v ∩ c arbitrarily and join each pair by an edge labelled c. This gives a multigraph Γ on v in which the degree of q equals its column weight, ≥ δ. If Γ has parallel edges (q and q' are paired in two different rows), {q, q'} is a cycle set of size 2. Otherwise Γ is a simple graph with fewer than n0(δ, l_max + 1) vertices, so its girth is ≤ l_max: take a shortest cycle q_1..q_l and let c_i be the label of the edge q_i q_{i+1}; a row gives q_i only one partner, so c_{i−1} ≠ c_i, and {q_i} is a cycle set. ∎

**SPLIT_CYCLE l_max t g_1..g_t** — Requires: In = ∅; 3 ≤ l_max ≤ 12; δ = the minimum column weight of the qubits of F is ≥ 3, and W < n0(δ, l_max + 1); every g_i permutes rows and maps Out onto Out, and in a class context also preserves classes. Children: the orbits of ⟨g_1..g_t⟩ on F are ordered as O_1..O_k by their highest-priority members (the representative r_j is that member; for t = 0 every qubit is its own orbit); for j = 1..k in turn, take all cycle sets T with r_j ∈ T, T ⊆ F \ (O_1 ∪ … ∪ O_{j−1}) and |T| ≤ l_max, ordered within the same j lexicographically by (|T|, the list of priority ranks of the qubits of T in increasing order); each T gives a child (In = T, Out) with cycle-length context γ = |T|. For t ≥ 1 the subtrees are non-canonical. If there is no such cycle set, the node is closed. The checker exposes the same enumeration as `cycle_children(H, order, out, syms, gens, lmax)` in `distcert.verify.cert.fast_checker`; it runs the checker's code and returns the children in the checker's order (it does not check the record's other requirements).
Correctness: let v ∈ C(N). By Lemma F, v contains a cycle set; take a smallest one, T*, so |T*| = γ(v) ≤ l_max. The qubit q of T* whose orbit has the smallest index lies in O_j, and T* is disjoint from O_1..O_{j−1}. Some π in the group maps q to r_j; π permutes rows, so π(T*) is a cycle set of the same size that contains r_j and is disjoint from O_1..O_{j−1} (the orbits are invariant under π), i.e. one of the children T of group j. π(v) ∈ M_W (automorphism), π(v) ∩ Out = π(v ∩ Out) = ∅, γ(π(v)) = γ(v) = |T|, and in a class context π preserves classes, so the class conditions hold: π(v) belongs to the cover of child T. For t = 0, π is the identity and v itself is in the cover, which also holds for v*; for t ≥ 1 the cover contains π(v), so the subtrees are marked non-canonical.

### Closure rules

Let b = W − w (the remaining budget).

**CLOSE_PACK h c_1..c_h** — Requires the c_j to be distinct terms whose sets free(c_j) are pairwise disjoint, and w + h > W.
Correctness: by Facts A, B and D, v ∈ C(N) has at least one qubit in every free(c_j); these sets are disjoint, so |v| ≥ w + h > W.

**CLOSE_LP D h (c_1 y_1)..(c_h y_h)** — D and the y_j are positive integers. Requires the c_j to be distinct terms; for every free qubit q, ∑_{j: q ∈ free(c_j)} y_j ≤ D; and w + ⌈∑ y_j / D⌉ > W.
Correctness: let v ∈ C(N) and x = v ∩ F. By Facts A, B and D, ∑_j y_j ≤ ∑_j y_j·|x ∩ free(c_j)| = ∑_{q ∈ x} ∑_{j: q ∈ free(c_j)} y_j ≤ D·|x|, so |v| = w + |x| ≥ w + ⌈∑ y_j / D⌉ > W. (CLOSE_PACK is the special case D = 1, y_j = 1; the bound ⌈|s|/Δ⌉ of Lee et al. is also a special case.)

**CLOSE_LIN** — Let V = { v : H v = 0, v is 1 on In and 0 on Out }. Requires V = ∅ or V ⊆ rowspace(G). The checker verifies this by Gaussian elimination.
Correctness: C(N) ⊆ V, and V contains no nontrivial logical.

**CLOSE_ENUM** — V as above. If V = ∅, the node is closed. Otherwise V = v_0 + span(K), and dim K ≤ 16 is required. The checker enumerates all elements of V: if some element has weight ≤ W and is not in rowspace(G), **the level fails** (counterexample; the witness is reported, and the next record must be ABORT); otherwise the node is closed.
Correctness: C(N) ⊆ V, and V contains no nontrivial logical of weight ≤ W.

**CLOSE_STAB r j_1..j_r** — The j_i are distinct row indices of G, 1 ≤ r ≤ 64. Let g = G[j_1] + … + G[j_r] (its support is the symmetric difference of the supports). Requires 2·|In ∩ g| > |g|.
Correctness: let v ∈ C(N). |v ∩ g| ≥ |In ∩ g| > |g|/2, so |v + g| = |v| + |g| − 2|v ∩ g| < |v|. g ∈ rowspace(G) ⊆ ker H, so v + g ∈ ker H; v ∉ rowspace(G), so v + g ∉ rowspace(G). Then v + g is a nontrivial logical lighter than v, contradicting the minimality of v.
**Equality case** (not in a non-canonical subtree, and only when the header's layout byte allows it, see the table in section 8): if 2·|In ∩ g| = |g|, g ≠ 0, and the highest-priority qubit p of g is not in In, the node is also closed. Correctness: let v* ∈ C*(N). If v* also contained a qubit of g outside In, then |v* ∩ g| > |g|/2 and v* + g would be lighter, a contradiction; so v* ∩ g = In ∩ g, and v* + g has the same weight as v* and is also a nontrivial logical. Since p ∉ In, v* is 0 at p and v* + g is 1 at p; no qubit of higher priority than p is in g, so the two vectors agree there. Hence v* + g is larger than v*, contradicting the definition of v*.

**CLOSE_SUBSET k q_1..q_k** — The q_i are distinct and all in In, 1 ≤ k < w, and H(q_1 + … + q_k) = 0 (on all original rows of H).
Correctness: u = {q_i} is a nonempty proper subset of In and hence of every v ∈ C(N), and H u = 0, contradicting the lemma.

**CLOSE_TAIL c** — Requires σ_c = 1 (c is a genuine odd check, original or extra) and b ≤ 2. The checker verifies that there is no C ⊆ F with 1 ≤ |C| ≤ b and H·C = σ (on all original rows of H).
Correctness: let v ∈ C(N) and C = v \ In. Then C ⊆ F, |C| = |v| − w ≤ b, and H C = H v + H In = σ ≠ 0 (at an open node, σ_c = 1 implies σ ≠ 0), so such a C exists, a contradiction. The check c only makes the verification cheap: by Fact A, C meets free(c) in exactly one qubit (|C| ≤ 2 and the intersection is odd), so the checker only needs to search for C starting from free(c).

**CLOSE_DP mode** — mode ∈ {0, 1}; requires the DP section of the header (section 6). Let the qubits of F, in DP order, be f_1..f_t. A **query** is a set R of constraint rows, each row r with a target bit τ_r; its value is

    μ = min{ |C| : C ⊆ F, ⟨r, C⟩ = τ_r for every r ∈ R }   (∞ if there is no solution).

Mode 0 makes a single query: R = the DP rows (section 6), τ_r = ⟨r, In⟩. Mode 1 makes one query per logical row ℓ (section 6): R = the DP rows ∪ {ℓ}, with τ of the DP rows as above and τ_ℓ = 1 + ⟨ℓ, In⟩. Requires μ > b for every query, and b ≤ 250.
Correctness: let v ∈ C(N); then C = v \ In ⊆ F and |C| ≤ b. The DP rows all lie in rowspace(H), so ⟨r, v⟩ = 0 and hence ⟨r, C⟩ = ⟨r, In⟩ = τ_r: C is a solution of the mode-0 query, so μ ≤ b, a contradiction. Mode 1: v ∈ ker H and v ∉ rowspace(G); the header guarantees span(rows of H ∪ L) ⊇ ker G, so if v were orthogonal to every logical row, then v ⊥ ker G and v ∈ (ker G)^⊥ = rowspace(G), a contradiction; so ⟨ℓ, v⟩ = 1 for some ℓ, i.e. ⟨ℓ, C⟩ = 1 + ⟨ℓ, In⟩: C is a solution of that query, a contradiction. The DP rows need not span rowspace(H): using fewer constraints only makes the query values smaller (a relaxation) and does not affect correctness.
**Width and work** (whether the record is rejected depends only on the integers below, so that all implementations of the checker agree): for each query, first handle the rows that have no qubit in F: a row with τ_r = 0 is dropped; a row with τ_r = 1 makes the query unsolvable (μ = ∞, and the query counts no work). For every other row r, let a_r ≤ e_r be its first and last positions among f_1..f_t; the width at position j is ω_j = |{r : a_r ≤ j ≤ e_r}|. Requires max_j ω_j ≤ 28 for every query, and the sum of ∑_j 2^{ω_j} over all queries ≤ 2^34. Otherwise the record is rejected (dp_width / dp_work), before μ is evaluated.
μ is computed by the standard trellis dynamic programming: process f_1..f_t in order; the state is the partial parity on the rows that have started but not yet ended, and for each state only the minimum weight is kept; after a row's last position has been processed, only the states in which its parity equals τ_r are kept, and the row is removed from the state. The number of states is at most 2^{ω_j}. Implementations may differ, but the computed μ must be exact.

**CLOSE_PROJ p** — p is the index of a projection term of the header (section 6). The projection term gives a projection P (pairwise disjoint qubit groups S_1..S_{n'}; the t-th coordinate of P v is ⟨1_{S_t}, v⟩), projected check rows H', a vector y, a class index j and an integer D. Requires the node to be in class context j, and D > W.
Correctness (Lemma E): let v ∈ C(N). For every row r' of H', the header guarantees that its lift Σ_{t ∈ r'} 1_{S_t} lies in rowspace(H), so ⟨r', P v⟩ = 0 and P v ∈ ker H'. The header guarantees Σ_{t ∈ y} 1_{S_t} + ℓ_j ∈ rowspace(H), so ⟨y, P v⟩ = ⟨ℓ_j, v⟩ = 1. The header guarantees that every u ∈ ker H' with ⟨y, u⟩ = 1 has |u| ≥ D, so |P v| ≥ D. The groups are pairwise disjoint, and every coordinate of P v that is 1 corresponds to at least one qubit of v in that group, so |v| ≥ |P v| ≥ D > W, contradicting v ∈ M_W. (Example: for sector X of a hypergraph product code HGP(H1, H2), a class b ⊗ e_t of the left block (b ∈ ker H1) can use the groups S_u = supp(b) × {u}, H' = H2 and y = e_t; P v then lies in ker H2, and D is the distance of the classical code ker H2.)

**CLOSE_CYCLE l q_1..q_l c_1..c_l** — Requires the node to have a cycle-length context γ, and 2 ≤ l < γ; the q_i are distinct and all in In; the c_i are original rows of H with q_i, q_{i+1} ∈ c_i and c_{i−1} ≠ c_i (indices modulo l).
Correctness: In contains a cycle set of size l, and v ⊇ In, so γ(v) ≤ l < γ, contradicting the condition of the context.

## 6. Header and symmetries

The DP, region, class and projection sections exist only when the header's layout byte provides them (see the table in section 8).

- **ORDER**: a permutation order[0..n−1] of the qubits; order[i] is the qubit of priority rank i (order[0] is the highest). If none is given, it is the identity permutation. The priority determines the order of the children and defines the canonical vector (section 2), and hence whether the equality case of CLOSE_STAB can close.
- **Extra checks** and **regions**: see section 3. A region that occurs again in a later certificate of the same stream is verified only once; the same holds for a list of class rows.
- **Symmetry g**: given as an image list img[0..n−1]. The checker verifies that img is a permutation, that every row r of H, mapped to π(r) (with support img(supp r)), is still in rowspace(H), and likewise that every row of G is mapped into rowspace(G). π is a bijective linear map, so π(rowspace H) = rowspace H and π(rowspace G) = rowspace G; π preserves inner products, so π(ker H) = ker H. Hence π maps nontrivial logicals to nontrivial logicals of the same weight, and π(M_W) = M_W.
  The checker also records two further properties of each symmetry. A symmetry that lacks them does not make the header invalid; it just cannot be used where the property is required:
  - **permutes rows**: π maps the original rows of H (as supports, counted with multiplicity) one-to-one onto original rows of H. Then π maps cycle sets to cycle sets of the same size;
  - **preserves classes**: π(ℓ_i) + ℓ_i ∈ rowspace(H) for every logical class row ℓ_i. If every generator preserves classes, so does the group they generate (π preserves rowspace(H)).
- **DP section** (optional; required by CLOSE_DP):
  - DP order: a permutation of the qubits, independent of ORDER;
  - DP rows: a number of vectors (given by their supports), each of which must lie in rowspace(H), which the checker verifies by elimination; if there are none, the DP rows are the original rows of H;
  - logical rows L: a number of vectors (given by their supports) such that span(rows of H ∪ L) ⊇ ker G; when at least one logical row is given, the checker verifies that a basis of ker G lies in this span. Mode 1 needs at least one logical row. The search can pick local representatives of the logical operators to make the DP width smaller.
- **Class section**: logical class rows ℓ_1..ℓ_r; when r ≥ 1, the checker verifies span(rows of H ∪ {ℓ_i}) ⊇ ker G (as for the logical rows of the DP section). Class terms f (section 3); the checker verifies f + ℓ_cls(f) ∈ rowspace(H).
- **Projection section**: a projection P is given by pairwise disjoint qubit groups S_1..S_{n'} and projected check rows H' (sets of coordinates in 1..n'); the checker verifies that the lift Σ_{t ∈ r'} 1_{S_t} of every row r' of H' lies in rowspace(H). For a projection term (P, j, D, y), the checker verifies Σ_{t ∈ y} 1_{S_t} + ℓ_j ∈ rowspace(H), and enumerates ker H' (its dimension must be ≤ 20) to verify that every u in it with ⟨y, u⟩ = 1 has |u| ≥ D (if there is no such u, every D holds).

## 7. Theorem

If, for a level W, the checker reads END and accepts (every node of the tree is closed by the rules above, with no counterexample), then P(W) holds, i.e. d ≥ W + 1 (d ≥ W + 2 for an even W under even-weight rounding, and for an odd W under odd-weight rounding).

Proof: post-order induction on the tree. A leaf has C* = ∅ by an automatic closure or a closure record; at a branching node every child has C* = ∅, so the correctness of the branching rule gives C* = ∅ for the node. Hence C*(root) = M*_W = ∅, i.e. P(W). Contexts only add conditions to the covers, and the correctness proofs of the rules are already written for covers with these conditions. ∎

## 8. Binary format

All integers are unsigned LEB128 variable-length integers (varints below) of at most 5 bytes, with value < 2^32.

```
"FDLB"              4 bytes
layout              1 byte, 1..5; determines which header sections exist and which records may be used
                    (see the table below)
header_len          4 bytes, little-endian; at most 2^26 (otherwise rejected at offset 5, header_size)
header              header_len bytes, filled exactly by the fields:
    n, m                        varint; must equal n of the instance and the number of rows of H
    order_flag                  varint: 0 = identity; 1 = followed by n varints (order[0..n-1])
    e                           varint: number of extra checks (≤ 64m); each: k (1 ≤ k ≤ m), then k distinct
                                original row indices; the sum of k over all extra checks ≤ 128m
    T                           varint: number of symmetries (≤ 256); each: n varints (img[0..n-1])
  [DP section]
    dp_flag                     varint: 0 = no DP section; 1 = present:
        dp_order                n varints (a permutation)
        r_D                     varint: number of DP rows (0 = use the original rows of H; otherwise ≤ 4m);
                                each row: k (1 ≤ k ≤ n), then k distinct qubits
        r_L                     varint: number of logical rows (≤ n); each row as above
                                the sum of k ≤ 2^22 for the DP rows, and separately for the logical rows
  [regions]
    R                           varint: number of regions (≤ 64); each: k (1 ≤ k ≤ n), then k distinct qubits;
                                the sum of k over all regions ≤ 2^20; a region whose complement supports a
                                nontrivial logical is rejected (region_not_correctable)
  [class and projection sections]
    r                           varint: number of logical class rows (≤ n); each: k (1 ≤ k ≤ n), then k distinct
                                qubits; class rows that together with the rows of H do not span ker G are rejected
                                (class_rows_span)
    s                           varint: number of class terms; each: cls (1..r), k (1 ≤ k ≤ n), then k distinct
                                qubits; a term not in its declared class is rejected (class_term_class)
    P                           varint: number of projections; each: n' (1..n), then n' groups, each k ≥ 1
                                followed by k distinct qubits, the groups pairwise disjoint (otherwise
                                projection_groups); then h' (≤ 2^22) projected rows, each k (1 ≤ k ≤ n')
                                followed by k distinct coordinates, numbered from 0 (0..n'-1); a row whose
                                lift is not in rowspace(H) is rejected (projection_lift)
    s'                          varint: number of projection terms (≤ 2^16); each: projection index, cls (1..r),
                                D (≥ 1), k (1 ≤ k ≤ n'), then k distinct coordinates (y); rejected as
                                projection_term_class if the class does not match, projection_term_bound if
                                D exceeds the actual minimum weight, projection_dim if dim ker H' > 20
                                If r = 0, then s, P and s' must all be 0 (rejected as class_absent, or as
                                class_term / projection_term when an invalid class or projection index is read
                                first). The sum of k ≤ 2^22 for the class rows, for the class terms, for the
                                projection groups and for the projected rows, each counted separately.
body: a sequence of level blocks
    0x01 LEVEL W                start a level (0 ≤ W ≤ n)
       ... tree records (section 5) ...
    0x02 END                    the tree of the level is complete
    0x03 ABORT                  abandon the level (allowed whenever a record is expected; required after a
                                counterexample)
```

The bracketed sections are present only for the values of the layout byte listed in this table:

| layout | header sections after T | records | terms (section 3) | equality case of CLOSE_STAB |
|---|---|---|---|---|
| 1 | none | 0x10–0x13, 0x20–0x23 | odd checks | not available |
| 2 | DP section | 0x10–0x13, 0x20–0x27 | odd checks | not available |
| 3 | DP section | 0x10–0x13, 0x20–0x27 | odd checks | available |
| 4 | DP section, regions | 0x10–0x13, 0x20–0x27 | odd checks, unhit regions | available |
| 5 | DP section, regions, class and projection sections | 0x10–0x15, 0x20–0x29 | odd checks, unhit regions, odd class terms | available |

All five values are accepted; layout 5 provides every section and record. A record that is not available under the certificate's layout is rejected as an unknown opcode (unexpected_op); a term index beyond the range declared by the header is rejected as out of range (check_range).

**Certificate streams.** The stream of one sector may consist of several certificates in a row: wherever a new level may start (after the header of a certificate, or after END or ABORT), a new complete certificate ("FDLB", layout, header_len, header) may appear. The levels after it are checked under the new header (priority order, extra checks, symmetries, DP section, regions, class section, projection section and layout byte are all replaced by the new ones), and the levels already checked still count. The first byte of the magic, 0x46, is not an opcode, so the checker reads it as the start of a header when it sees it between levels; header bytes that appear in the middle of a level are read as records and rejected. A search that wants to start a new certificate while a level is unfinished must first end that level with ABORT. Distcert keeps the stream of each sector in its own file, `certificate_X.bin` and `certificate_Z.bin`.

Tree records:

| Opcode | Record | Arguments |
|---|---|---|
| 0x10 | SPLIT_CHECK | c |
| 0x11 | SPLIT_CHECK_ORD | c k a_1..a_k (k ≤ n) |
| 0x12 | SPLIT_QUBIT | q |
| 0x13 | SPLIT_SYM | t g_1..g_t (t ≤ 256) |
| 0x14 | SPLIT_CLASS | — |
| 0x15 | SPLIT_CYCLE | l_max t g_1..g_t (t ≤ 256; at most 2^22 children, at most 2^26 cycles found by the enumeration before repeated sets are merged, at most 2^32 enumeration steps; otherwise rejected as cycle_count / cycle_work) |
| 0x20 | CLOSE_PACK | h c_1..c_h (1 ≤ h ≤ m + e + R + s) |
| 0x21 | CLOSE_LP | D h c_1 y_1 .. c_h y_h (1 ≤ D, y_j ≤ 2^20; 1 ≤ h ≤ m + e + R + s) |
| 0x22 | CLOSE_LIN | — |
| 0x23 | CLOSE_ENUM | — |
| 0x24 | CLOSE_STAB | r j_1..j_r (distinct, 1 ≤ r ≤ 64) |
| 0x25 | CLOSE_SUBSET | k q_1..q_k (1 ≤ k ≤ n) |
| 0x26 | CLOSE_TAIL | c |
| 0x27 | CLOSE_DP | mode (0 or 1) |
| 0x28 | CLOSE_PROJ | p |
| 0x29 | CLOSE_CYCLE | l q_1..q_l c_1..c_l (2 ≤ l ≤ 12) |

## 9. Check results

- **rejected**: the stream contains something that does not conform (a format error, an out-of-range value, a rule whose conditions do not hold, records out of step within a level, or a record other than ABORT after a counterexample). The checker reports a short reason (such as `dp_width` or `region_not_correctable`) and the offset (below). If the stream of either sector is rejected, the lower bounds of both sectors are void, including those of levels accepted before the rejection (the certified lower bound is then 0).
- The outcome of each level: **proved** (END read and accepted), **failed** (a counterexample occurred; a witness is attached), **aborted**, or **incomplete** (the stream ended in the middle of the level, for example because the search reached its time limit).
- The certified lower bound of a sector, L_s, is the largest distance lower bound for that sector given by its proved levels (0 if no level is proved). The lower bound on the distance of the code is L = min(L_X, L_Z); once a declared duality has been verified, L = max(L_X, L_Z) (section 11). When only one sector is asked for (`lower_bound` with `sector="X"` or `"Z"`), the result is the bound of that sector.
- The counterexample of a failed level is a nontrivial logical operator of that sector, and the caller uses it as an upper bound on the distance. The checker found it by its own computation, so it stays a valid upper bound even if the stream is rejected later.
- For each level, the checker also reports the stream offset just past its END or ABORT record and the number of nodes entered in the level (including automatically closed nodes); for a failed level, also the offset just past the record at which it found the counterexample.
- Rejection offsets: a wrong magic and a wrong layout byte are reported at offsets 0 and 4 (they are checked as soon as the stream contains these bytes, without waiting for the rest of the header); a header_len over the limit at offset 5; every error in the contents of the header at the start of the header, offset 9. For a later certificate in a stream, these offsets count from where that certificate starts. Tree records (including malformed varints in them) and LEVEL records are reported at the offset of the record's first byte. A record is read in full before it is checked, so a stream that ends in the middle of a record only leaves the level incomplete and is not rejected. The exceptions are malformed varints, which are rejected as soon as they are read, and the counts in a record, whose ranges are checked as soon as they are read, so that a count out of range is rejected at once: k of SPLIT_CHECK_ORD (k ≤ n); t of SPLIT_SYM and of SPLIT_CYCLE (t ≤ 256); h of CLOSE_PACK and CLOSE_LP (1 ≤ h ≤ m + e + R + s, the number of term indices declared by the header); r of CLOSE_STAB (1 ≤ r ≤ 64); k of CLOSE_SUBSET (first checked against 1 ≤ k ≤ n); l of CLOSE_CYCLE (2 ≤ l ≤ 12).
- The witness attached to a failed level: for R2 it is In; CLOSE_ENUM may report any nontrivial element of V of weight ≤ W, and different implementations may report different elements (all of them genuine logical operators).

## 10. Checking cost

A very short record can make the checker do a lot of work: SPLIT_CYCLE enumerates all short cycle sets (on bivariate bicycle codes with l_max = 8, about 60,000 to 90,000 per representative; under one header, the enumeration for the same l_max, generators and Out is done only once), a projection term makes the checker enumerate ker H' when it reads the header (up to 2^20 vectors), CLOSE_ENUM enumerates up to 2^16 vectors, CLOSE_LIN is a Gaussian elimination, SPLIT_SYM an orbit computation, CLOSE_DP up to 2^34 state updates (checking it costs as much as computing it; there is no "hard to prove, easy to check" asymmetry), and CLOSE_TAIL a search for completions starting from free(c). The limits above (header length, extra checks, enumeration dimensions) only guard against extreme cases; they do not make the checking time proportional to the length of the certificate.

## 11. Duality

A qubit permutation π (an image list img[0..n−1], in the qubit labels of the input code) is an X↔Z duality if it maps every row of Hz into rowspace(Hx) and every row of Hx into rowspace(Hz). The search may declare such a permutation (only its first declaration is kept). The caller verifies a declared duality before using it: img must be a permutation, and both inclusions must hold row by row. A declaration that fails verification is not used, and the bounds then combine as min(L_X, L_Z).

Theorem: such a π maps the nontrivial logicals of sector X one-to-one onto the nontrivial logicals of sector Z of the same weight, so d_X = d_Z.
Proof: π is a linear bijection that preserves weights and inner products. By the inclusions, dim π(rowspace Hz) = rank Hz ≤ rank Hx and dim π(rowspace Hx) = rank Hx ≤ rank Hz, so the two ranks are equal, π(rowspace Hz) = rowspace Hx and π(rowspace Hx) = rowspace Hz. x is a logical of sector X (Hz x = 0, i.e. x ⊥ rowspace Hz) if and only if π(x) ⊥ π(rowspace Hz) = rowspace Hx, i.e. Hx π(x) = 0; and x ∉ rowspace Hx if and only if π(x) ∉ rowspace Hz. ∎

Once the duality has been verified, the lower bound proved in either sector is a lower bound for both: L = max(L_X, L_Z). A code with such a duality therefore needs a proof in one sector only. `lower_bound` and `upper_bound`, when no sector is given, also look for a duality themselves and verify it in the same way; `verify_certificates(Hx, Hz, certificate_dir, duality)` accepts the duality reported in `Result.duality` and verifies it again before combining the sectors this way.
