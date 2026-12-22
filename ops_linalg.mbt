// Matrix products and decompositions.

///|
/// Multiplies matrices, or stacks of matrices whose outer dimensions broadcast.
pub fn Tensor::mat_mul(
  self : Tensor,
  b : Tensor,
  transpose_a~ : Bool = false,
  transpose_b~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    let dtype = @kernel.upcast_type(self.dtype, b.dtype)
    let a = self.cast(dtype)
    let b = b.cast(dtype)
    let (ra, rb) = (a.rank(), b.rank())
    guard ra >= 2 && rb >= 2 else {
      raise TfError::ShapeMismatch(
        "Error in mat_mul: inputs must have at least rank 2, got ranks \{ra} and \{rb}.",
      )
    }
    let (rows, inner) = if transpose_a {
      (a.shape[ra - 1], a.shape[ra - 2])
    } else {
      (a.shape[ra - 2], a.shape[ra - 1])
    }
    let (inner_b, cols) = if transpose_b {
      (b.shape[rb - 1], b.shape[rb - 2])
    } else {
      (b.shape[rb - 2], b.shape[rb - 1])
    }
    guard inner == inner_b else {
      raise TfError::ShapeMismatch(
        "Error in mat_mul: inner shapes (\{inner}) and (\{inner_b}) of Tensors with shapes \{show_shape(a.shape)} and \{show_shape(b.shape)} and transposeA=\{transpose_a} and transposeB=\{transpose_b} must match.",
      )
    }
    let oa = a.shape[:ra - 2].to_owned()
    let ob = b.shape[:rb - 2].to_owned()
    let outer = broadcast_shape(oa, ob)
    // The kernel repeats a single matrix by itself; anything else is expanded here.
    let flat = (x : Tensor, o : Array[Int32]) => {
      let tail = x.shape[x.rank() - 2:].to_owned()
      if size_of(o) == 1 || o == outer {
        x.reshape([size_of(o)] + tail)
      } else {
        x.broadcast_to(outer + tail).reshape([size_of(outer)] + tail)
      }
    }
    run1(MatMul(transpose_a~, transpose_b~), [flat(a, oa), flat(b, ob)]).reshape(
      outer + [rows, cols],
    )
  })
}

///|
/// The product of vectors and matrices, where vectors act as rows on the left and as
/// columns on the right.
pub fn Tensor::dot(self : Tensor, b : Tensor) -> Tensor raise TfError {
  tidy(() => {
    match (self.rank(), b.rank()) {
      (1, 1) => self.reshape([1, -1]).mat_mul(b.reshape([-1, 1])).reshape([])
      (1, 2) => self.reshape([1, -1]).mat_mul(b).reshape([b.shape[1]])
      (2, 1) => self.mat_mul(b.reshape([-1, 1])).reshape([self.shape[0]])
      (2, 2) => self.mat_mul(b)
      (p, q) =>
        raise TfError::ShapeMismatch(
          "Error in dot: inputs must all be rank 1 or 2, but got ranks \{p} and \{q}.",
        )
    }
  })
}

///|
/// All products of an element of `self` and one of `b`.
pub fn Tensor::outer_product(self : Tensor, b : Tensor) -> Tensor raise TfError {
  tidy(() => self.reshape([-1, 1]).mat_mul(b.reshape([1, -1])))
}

///|
/// Sums products of tensors, as described by an equation like `"ij,jk->ik"`.
///
/// Indices missing from the output are summed over; without `->`, the output has the
/// indices that occur once, in alphabetical order. An index can not be repeated
/// within one operand.
pub fn einsum(equation : String, xs : Array[Tensor]) -> Tensor raise TfError {
  tidy(() => {
    let equation = equation.replace_all(old=" ", new="")
    let (left, output) = match equation.find("->") {
      Some(i) => (equation[:i].to_owned(), Some(equation[i + 2:].to_owned()))
      None => (equation, None)
    }
    let terms = left.split(",").map(t => t.to_owned().to_array()).collect()
    guard terms.length() == xs.length() else {
      raise TfError::InvalidArgument(
        "Expected \{terms.length()} input tensors, received \{xs.length()}",
      )
    }
    let sizes : Map[Char, Int32] = Map([])
    let uses : Map[Char, Int32] = Map([])
    for t, term in terms {
      guard term.length() == xs[t].rank() else {
        raise TfError::ShapeMismatch(
          "The rank of input \{t} does not match its indices in '\{equation}'",
        )
      }
      for d, c in term {
        guard c is ('a'..<='z' | 'A'..<='Z') else {
          raise TfError::InvalidArgument(
            "Invalid index '\{c}' in '\{equation}'",
          )
        }
        guard term.iter().filter(e => e == c).count() == 1 else {
          raise TfError::Unsupported(
            "Cannot support einsum equations with duplicate axes in one operand",
          )
        }
        let size = xs[t].shape[d]
        guard sizes.get(c).unwrap_or(size) == size else {
          raise TfError::ShapeMismatch(
            "Index '\{c}' has different sizes in '\{equation}'",
          )
        }
        sizes[c] = size
        uses[c] = uses.get(c).unwrap_or(0) + 1
      }
    }
    let output = match output {
      Some(o) => o.to_array()
      None => {
        let o = []
        for c, n in uses {
          if n == 1 {
            o.push(c)
          }
        }
        o.sort()
        o
      }
    }
    for c in output {
      guard sizes.contains(c) else {
        raise TfError::InvalidArgument(
          "Output index '\{c}' is not in the inputs",
        )
      }
    }
    // Bring one more operand in at a time, summing over an index as soon as neither
    // the output nor the remaining operands need it.
    let mut x = xs[0]
    let mut dims = terms[0]
    for t in 0..<xs.length() {
      let later = output.copy()
      for u in (t + 1)..<xs.length() {
        later.append(terms[u])
      }
      if t > 0 {
        let next = contract(x, dims, xs[t], terms[t], later)
        x = next.0
        dims = next.1
      }
      let unused = []
      for d, c in dims {
        if !later.contains(c) {
          unused.push(d)
        }
      }
      if !unused.is_empty() {
        x = x.sum(axis=unused)
        dims = dims.filter(c => later.contains(c))
      }
    }
    x.transpose(perm=output.map(c => dims.search(c).unwrap()))
  })
}

///|
/// Multiplies two operands with a batched matrix product. Returns indices
/// `[shared and still needed..., only in a..., only in b...]`.
fn contract(
  a : Tensor,
  da : Array[Char],
  b : Tensor,
  db : Array[Char],
  needed : Array[Char],
) -> (Tensor, Array[Char]) raise TfError {
  let batch = da.filter(c => db.contains(c) && needed.contains(c))
  let summed = da.filter(c => db.contains(c) && !needed.contains(c))
  let free_a = da.filter(c => !db.contains(c))
  let free_b = db.filter(c => !da.contains(c))
  let arrange = (
    x : Tensor,
    dims : Array[Char],
    last : Array[Char],
    mid : Array[Char],
  ) => {
    let order = batch + mid + last
    let x = x.transpose(perm=order.map(c => dims.search(c).unwrap()))
    let n = batch.length()
    let m = n + mid.length()
    x.reshape([
      size_of(x.shape[:n].to_owned()),
      size_of(x.shape[n:m].to_owned()),
      size_of(x.shape[m:].to_owned()),
    ])
  }
  let shape_of = (x : Tensor, dims : Array[Char], which : Array[Char]) => {
    which.map(c => x.shape[dims.search(c).unwrap()])
  }
  let r = arrange(a, da, summed, free_a).mat_mul(
    arrange(b, db, summed, free_b),
    transpose_b=true,
  )
  (
    r.reshape(
      shape_of(a, da, batch) + shape_of(a, da, free_a) + shape_of(b, db, free_b),
    ),
    batch + free_a + free_b,
  )
}

///|
/// Keeps a band around the diagonal and sets everything else to 0. A negative number
/// of diagonals keeps the whole triangle.
pub fn Tensor::band_part(
  self : Tensor,
  num_lower : Int32,
  num_upper : Int32,
) -> Tensor raise TfError {
  tidy(() => {
    let rank = self.rank()
    guard rank >= 2 else {
      raise TfError::ShapeMismatch(
        "band_part(): Rank must be at least 2, got \{rank}.",
      )
    }
    let (rows, cols) = (self.shape[rank - 2], self.shape[rank - 1])
    guard num_lower <= rows && num_upper <= cols else {
      raise TfError::InvalidArgument(
        "band_part(): the band (\{num_lower}, \{num_upper}) must not exceed the matrix (\{rows}, \{cols}).",
      )
    }
    let mask = Array::makei(rows * cols, k => {
      let d = k / cols - k % cols
      (num_lower < 0 || d <= num_lower) && (num_upper < 0 || -d <= num_upper)
    })
    self.mul(tensor(mask, shape=[rows, cols]).cast(self.dtype))
  })
}

///|
/// Turns the rows of a matrix into orthonormal vectors spanning the same space.
pub fn Tensor::gram_schmidt(self : Tensor) -> Tensor raise TfError {
  tidy(() => {
    guard self.rank() == 2 && self.shape[0] <= self.shape[1] else {
      raise TfError::ShapeMismatch(
        "Gram-Schmidt: expected a matrix with at most as many rows as columns, got \{show_shape(self.shape)}",
      )
    }
    let ys : Array[Tensor] = []
    for x in self.unstack() {
      let mut x = x
      for y in ys {
        x = x.sub(y.mul(y.mul(x).sum()))
      }
      ys.push(x.div(x.norm()))
    }
    stack(ys)
  })
}

///|
/// QR decomposition of a matrix, or of every matrix in a stack, by Householder
/// reflections. Unless `full_matrices` is set, only the first columns of `Q` that
/// are needed to reproduce the input are returned.
pub fn Tensor::qr(
  self : Tensor,
  full_matrices~ : Bool = false,
) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    let rank = self.rank()
    guard rank >= 2 else {
      raise TfError::ShapeMismatch(
        "qr() requires input tensor to have a rank >= 2, but got rank \{rank}",
      )
    }
    if rank == 2 {
      return qr2d(self, full_matrices)
    }
    let outer = self.shape[:rank - 2].to_owned()
    let qs = []
    let rs = []
    for x in self.reshape([-1] + self.shape[rank - 2:].to_owned()).unstack() {
      let (q, r) = qr2d(x, full_matrices)
      qs.push(q)
      rs.push(r)
    }
    let q = stack(qs)
    let r = stack(rs)
    (
      q.reshape(outer + q.shape[1:].to_owned()),
      r.reshape(outer + r.shape[1:].to_owned()),
    )
  })
}

///|
fn qr2d(x : Tensor, full_matrices : Bool) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    let (m, n) = (x.shape[0], x.shape[1])
    let mut q = eye(m)
    let mut r = x
    for j in 0..<Int32::min(m, n) {
      // Reflect the rest of column j onto the j-th axis.
      let column = r.slice([j, j], [m - j, 1])
      let norm = column.norm()
      let head = r.slice([j, j], [1, 1])
      let s = head.greater(0).where_(-1.0, 1.0)
      let u = head.sub(s.mul(norm))
      let w = if j == m - 1 {
        ones([1, 1])
      } else {
        concat([ones([1, 1]), column.div(u).slice([1, 0], [-1, 1])])
      }
      let tau_w = s.mul(u).div(norm).neg().mul(w)
      let below = r.slice([j, 0], [m - j, n])
      let below = below.sub(tau_w.mat_mul(w.mat_mul(below, transpose_a=true)))
      r = if j == 0 { below } else { concat([r.slice([0, 0], [j, n]), below]) }
      let right = q.slice([0, j], [m, m - j])
      let right = right.sub(right.mat_mul(w).mat_mul(tau_w, transpose_b=true))
      q = if j == 0 {
        right
      } else {
        concat([q.slice([0, 0], [m, j]), right], axis=1)
      }
    }
    if !full_matrices && m > n {
      (q.slice([0, 0], [m, n]), r.slice([0, 0], [n, n]))
    } else {
      (q, r)
    }
  })
}
