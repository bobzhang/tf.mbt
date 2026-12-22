///|
/// How to read a column of a table.
pub(all) struct Column {
  /// `Str` keeps the text. `I32` rounds down, and `Bool` turns "true" and "1" into 1 and
  /// everything else into 0. By default, values that look like numbers are numbers.
  dtype : @tf.DType?
  /// Whether missing values are an error.
  required : Bool
  /// Replaces missing values.
  default : Value?
  /// Whether this is something to predict. It implies `required`, unless there is a
  /// default.
  label : Bool
}

///|
/// See `Column`.
pub fn column(
  dtype? : @tf.DType,
  required~ : Bool = false,
  default? : Value,
  label~ : Bool = false,
) -> Column {
  { dtype, required, default, label, }
}

///|
/// A row of a table, or a batch of rows.
pub(all) struct Row {
  features : Map[String, Value]
  /// The columns that are marked as labels.
  labels : Map[String, Value]
}

///|
pub impl @tf.TensorContainer for Row with fn tensors(self) {
  @tf.TensorContainer::tensors((self.features, self.labels))
}

///|
pub impl Element for Row with fn share(self) {
  {
    features: Element::share(self.features),
    labels: Element::share(self.labels),
  }
}

///|
pub impl Batch for Row with fn stack(rows) {
  {
    features: Batch::stack(rows.map(r => r.features)),
    labels: Batch::stack(rows.map(r => r.labels)),
  }
}

///|
/// Joins columns to a tensor whose last dimension has one element for each.
fn join_columns(columns : Map[String, Value]) -> @tf.Tensor raise @tf.TfError {
  guard !columns.is_empty() else {
    raise InvalidArgument("the table has no such columns")
  }
  let r = []
  for _, x in columns {
    r.push(x.to_tensor())
  }
  @tf.stack(r, axis=-1)
}

///|
/// All features as a tensor, in the order of the columns: for a batch, its shape is
/// `[rows, columns]`.
pub fn Row::xs(self : Row) -> @tf.Tensor raise @tf.TfError {
  join_columns(self.features)
}

///|
/// All labels as a tensor, like `xs`.
pub fn Row::ys(self : Row) -> @tf.Tensor raise @tf.TfError {
  join_columns(self.labels)
}

///|
/// A table with comma-separated values.
pub struct Csv {
  source : Source
  priv has_header : Bool
  priv column_names : Array[String]?
  priv columns : Map[String, Column]
  priv configured_only : Bool
  priv delimiter : Char
  /// Whether any number of delimiters is the same as one.
  priv merge : Bool
}

///|
/// Reads a table. Names of columns come from the first line, or from `column_names`.
///
/// - `columns`: how to read individual columns, by name
/// - `configured_only`: whether to leave out all others
/// - `delimiter`: separates values
/// - `delimit_whitespace`: any number of spaces separates values
///
/// ```mbt check
/// async test {
///   let table = @data.csv(@data.text("size,rooms,price\n70,3,200\n120,5,350\n"), columns={
///     "price": @data.column(label=true),
///   })
///   let batches = table.rows().batch(2).map(b => (b.xs(), b.ys())).to_array()
///   assert_eq(batches[0].0.data(), [70, 3, 120, 5])
///   assert_eq(batches[0].1.data(), [200, 350])
/// }
/// ```
pub fn csv(
  source : Source,
  has_header~ : Bool = true,
  column_names? : Array[String],
  columns~ : Map[String, Column] = Map([]),
  configured_only~ : Bool = false,
  delimiter? : Char,
  delimit_whitespace~ : Bool = false,
) -> Csv raise @tf.TfError {
  guard !(delimit_whitespace && delimiter is Some(_)) else {
    raise InvalidArgument(
      "Delimiter should not be provided when delimit_whitespace is true.",
    )
  }
  {
    source,
    has_header,
    column_names,
    columns,
    configured_only,
    delimiter: if delimit_whitespace {
      ' '
    } else {
      delimiter.unwrap_or(',')
    },
    merge: delimit_whitespace,
  }
}

///|
/// The names of all columns that `rows` returns.
pub async fn Csv::names(self : Csv) -> Array[String] {
  let mut names = []
  self.source.lines().iterate(lines => names = self.read_names(lines))
  if self.configured_only {
    names.filter(name => self.columns.contains(name))
  } else {
    names
  }
}

///|
/// Finds the names of all columns, and reads the header if there is one.
async fn Csv::read_names(self : Csv, lines : Stream[String]) -> Array[String] {
  let header = if self.has_header {
    guard lines.next() is Some(line) else {
      raise @tf.TfError::InvalidArgument("No data was found for CSV parsing.")
    }
    Some(self.split(line))
  } else {
    None
  }
  let names = match (self.column_names, header) {
    (Some(names), Some(header)) => {
      guard names.length() == header.length() else {
        raise @tf.TfError::InvalidArgument(
          "The length of provided columnNames (\{names.length()}) does not match the length of the header line read from file (\{header.length()}).",
        )
      }
      names
    }
    (Some(names), None) | (None, Some(names)) => names
    (None, None) =>
      raise @tf.TfError::InvalidArgument(
        "Column names must be provided if there is no header line.",
      )
  }
  let seen : Map[String, Unit] = Map([])
  for name in names {
    guard !seen.contains(name) else {
      raise @tf.TfError::InvalidArgument(
        "Duplicate column names found: \{name}",
      )
    }
    seen[name] = ()
  }
  for name, _ in self.columns {
    guard seen.contains(name) else {
      raise @tf.TfError::InvalidArgument(
        "The key \"\{name}\" provided in columns does not match any of the column names (\{names.join(",")}).",
      )
    }
  }
  names
}

///|
/// The rows of the table.
pub fn Csv::rows(self : Csv) -> Dataset[Row] {
  let lines = self.source.lines()
  {
    size: Unknown,
    open: group => {
      let lines = (lines.open)(group)
      let names = self.read_names(lines)
      lines.map(line => self.parse(names, line))
    },
  }
}

///|
fn Csv::parse(
  self : Csv,
  names : Array[String],
  line : String,
) -> Row raise @tf.TfError {
  let values = self.split(line)
  guard values.length() == names.length() else {
    raise InvalidArgument(
      "Invalid row in csv file. Should have \{names.length()} elements in a row, but got \{values.join(",")}",
    )
  }
  let row : Row = { features: Map([]), labels: Map([]), }
  for i, name in names {
    match self.columns.get(name) {
      None =>
        if !self.configured_only {
          row.features[name] = parse_value(values[i], None)
        }
      Some(column) => {
        let mut value = parse_value(values[i], column.dtype)
        if value is Missing {
          match column.default {
            Some(default) => value = default
            None =>
              if column.required || column.label {
                raise InvalidArgument(
                  "Required column \{name} is empty in this line: \{line}",
                )
              }
          }
        }
        if column.label {
          row.labels[name] = value
        } else {
          row.features[name] = value
        }
      }
    }
  }
  row
}

///|
/// Numbers as in most languages. Unlike with `parse_double`, words are not numbers.
fn parse_number(s : String) -> Double? {
  let s = s.trim()
  guard s.iter().any(c => c is ('0'..<='9')) &&
    s.iter().all(c => c is ('0'..<='9' | '+' | '-' | '.' | 'e' | 'E')) else {
    return match s {
      "Infinity" | "+Infinity" => Some(@double.infinity)
      "-Infinity" => Some(@double.neg_infinity)
      _ => None
    }
  }
  let digits = match s {
    ['+', .. rest] => rest
    s => s
  }
  Some(@string.parse_double(digits)) catch {
    _ => None
  }
}

///|
fn parse_value(s : String, dtype : @tf.DType?) -> Value {
  if s == "" {
    return Missing
  }
  match (dtype, parse_number(s)) {
    (Some(Str), _) => Text(s)
    (Some(Bool), _) =>
      Number(if s == "1" || s.to_lower() == "true" { 1 } else { 0 })
    (Some(I32), Some(x)) => Number(x.floor())
    (_, Some(x)) => Number(x)
    (_, None) => Text(s)
  }
}

///|
/// Splits a line. Values that contain the delimiter are in quotes, and quotes in these
/// are doubled.
fn Csv::split(self : Csv, line : String) -> Array[String] {
  let chars = line.iter().collect()
  let n = chars.length()
  let values = []
  let mut i = 0
  for ;; {
    if self.merge {
      while i < n && chars[i] == self.delimiter {
        i += 1
      }
      // Spaces at the end don't start another value.
      if i >= n && !values.is_empty() {
        break
      }
    }
    let value = StringBuilder()
    if i < n && chars[i] == '"' {
      i += 1
      while i < n {
        if chars[i] != '"' {
          value.write_char(chars[i])
          i += 1
        } else if i + 1 < n && chars[i + 1] == '"' {
          value.write_char('"')
          i += 2
        } else if i + 1 == n || chars[i + 1] == self.delimiter {
          i += 1
          break
        } else {
          // Not at the end of the value, so it belongs to it.
          value.write_char('"')
          i += 1
        }
      }
    } else {
      while i < n && chars[i] != self.delimiter {
        value.write_char(chars[i])
        i += 1
      }
    }
    values.push(value.to_string())
    if i >= n {
      break
    }
    // The delimiter
    i += 1
    if i >= n && !self.merge {
      values.push("")
      break
    }
  }
  values
}
