"""GF(2) linear algebra on Python integers for the fiber certificates: an echelon space that tracks combinations and
the accumulator that selects the class rows of the certificate."""


def support(v):
    out = []
    while v:
        b = v & -v
        out.append(b.bit_length() - 1)
        v ^= b
    return out


class Space:
    def __init__(self, rows=()):
        self.rows = {}
        self.tags = {}
        for v in rows:
            self.add(v)

    def reduce(self, v, tag=0):
        while v:
            p = v.bit_length() - 1
            if p not in self.rows:
                break
            v ^= self.rows[p]
            tag ^= self.tags[p]
        return v, tag

    def add(self, v, tag=0):
        v, tag = self.reduce(v, tag)
        if not v:
            return False
        p = v.bit_length() - 1
        self.rows[p], self.tags[p] = v, tag
        return True


class ProjectionAccumulator:
    """Class rows certified by projections, chosen greedily by decreasing projected distance until `dimension` of them
    are independent modulo rowspace(H); distance is then the smallest of their distances, and 0 before that."""

    def __init__(self, Hspace, dimension):
        self.Hspace = Hspace
        self.dimension = dimension
        self.projections = []
        self.candidates = []
        self.selected = []

    def add(self, projection, distances):
        pid = len(self.projections)
        self.projections.append(projection)
        for v, y, distance in zip(projection["logicals"], projection["ys"], distances):
            self.candidates.append((distance, v, y, pid))
        basis = Space()
        basis.rows = self.Hspace.rows.copy()
        basis.tags = self.Hspace.tags.copy()
        selected = []
        for candidate in sorted(self.candidates, key=lambda c: -c[0]):
            if basis.add(candidate[1]):
                selected.append(candidate)
                if len(selected) == self.dimension:
                    break
        self.selected = selected

    @property
    def distance(self):
        if self.selected and len(self.selected) == self.dimension:
            return self.selected[-1][0]
        return 0

    def certificate_data(self):
        used = {}
        classes, projections, terms = [], [], []
        for D, v, y, pid in self.selected:
            if pid not in used:
                used[pid] = len(projections)
                projections.append(self.projections[pid])
            classes.append(v)
            terms.append((used[pid], len(classes), D, y))
        return classes, projections, terms
