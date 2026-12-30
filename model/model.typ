#let tightUnder(body, label) = {
  math.underbrace(
    body,
    box(width: 0pt, place(top + center, box(width: 20em, align(center, text(size: 0.75em, label))))),
  )
}

#let tightOver(body, label) = {
  math.overbrace(
    body,
    box(width: 0pt, place(bottom + center, box(width: 20em, align(center, text(size: 0.75em, label))))),
  )
}

// -------------------------------

Assuming
- all ranks start/stop sending at the same time
- we have $R$ ranks, $r in [R]$

#line(length: 100%, stroke: 0.5pt)

Total redistribution time:
$
  T_"redist" = T_"pack" + T_"exchange" + T_"unpack"
$

Where the packing/unpacking depends on the number of bytes being packed and the number of copies:

$
  T_"pack" = max_r (
    tightUnder(a_"pack", "per-segment overhead") dot
    tightOver(s_r, "#segments") +
    tightUnder(b_"pack", "cost per byte") dot
    tightOver(b_r, \#"bytes")
  )
$

The exchange uses an $alpha-beta$ model:
$
  T_"exchange" = max_r (
    tightUnder(a_"exchange", "per-message overhead") dot
    tightOver(n_r, "#messages") +
    tightUnder(b_"exchange", "cost per byte") dot
    tightOver(v_r, "bytes exchanged")
  )
$

With the $a_"exchange"$ and $b_"exchange"$ parameters depending on the method/exchange group (for slabs, all ranks communicate; for pencils, only a subset have to exchange data)