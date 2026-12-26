// Printed figures use audited point estimates and post-lock measurements directly.
#let ink = rgb("#182430")
#let blue = rgb("#125573")
#let rust = rgb("#974221")
#let gridline = rgb("#c8d1d4")
#let data = json("results.json")
#let checks = json("diagnostics.json")
#let rep = json("replication.json")
#let refits = json("refits.json")
#let sens = json("inference.json")
#let num(x, n: 3, signed: false) = {
  let f = calc.pow(10,n)
  let z = calc.round(calc.abs(x) * f)
  let digits = str(calc.rem(z,f))
  let sign = if z == 0 { "" } else if x < 0 { "−" } else if signed { "+" } else { "" }
  sign + str(calc.quo(z,f)) + "." + "0" * (n - digits.len()) + digits
}
#let dur(x) = num(x, signed: true)
#let ci(xs) = "[" + dur(xs.first()) + ", " + dur(xs.last()) + "]"
#let tab(widths, headers, rows) = {
  set text(size: 9.3pt)
  set par(leading: 0.34em, justify: false)
  table(
    columns: widths, stroke: none, inset: (x: 4pt, y: 3.8pt),
    align: (x,y) => if x == 0 {left + horizon} else {right + horizon},
    table.hline(stroke: 0.8pt + ink),
    table.header(..headers.map(s => strong(s))),
    table.hline(stroke: 0.38pt + ink),
    ..rows.flatten().map(x=>[#x]), table.hline(stroke: 0.75pt + ink),
  )
}
#let plotlabel(v) = text(size:8.7pt,fill:ink)[#v]
#let forest() = {
  let comparisons = (
    ("D3 vs D1","d3-d1"),
    ("MLP vs OLS","net-ols"),
    ("Parallel vs serial","parallel-d3"),
  )
  layout(size => {
    let leftpad = 100pt
    let xx(d) = leftpad + (size.width - leftpad - 14pt) * ((d + 2) / 2.4)
    block(width:100%, height:136pt,[
      #for t in (-2,-1.5,-1,-0.5,0) {
        place(top+left, dx:xx(t),dy:18pt,line(length:95pt,angle:90deg,stroke:if t == 0 {0.8pt + ink} else {0.4pt + gridline}))
        place(top+left,dx:xx(t)-12pt,dy:117pt,box(width:24pt,align(center,plotlabel(str(t)))))
      }
      #for (i,cmp) in comparisons.enumerate() {
        let yy = 31pt + i * 32pt
        place(top+left, dy:yy - 4pt, plotlabel(cmp.first()))
        for (j,cohort) in ("main","holdout").enumerate() {
          let e = data.at(cohort).pairs.at(cmp.last())
          let color = (blue,rust).at(j)
          let y = yy + j*10pt - 5pt
          place(top+left,dx:xx(e.interval.first()),dy:y,
            line(length:xx(e.interval.last()) - xx(e.interval.first()),stroke:1.6pt+color))
          place(top+left,dx:xx(e.delta)-2.8pt,dy:y - 2.8pt,
            if j == 0 {circle(radius:2.8pt,fill:color)} else {square(size:5.6pt,fill:color)})
        }
      }
      #place(top+left,dx:1pt,dy:0pt,text(size:9pt,fill:blue)[● Main])
      #place(top+left,dx:68pt,dy:0pt,text(size:9pt,fill:rust)[■ Held out])
      #place(top+right,dy:0pt,plotlabel("Paired median difference (s)"))
    ])
  })
}
#let feature-example() = {
  let diagnostic = checks.example
  let item(r, title) = align(center)[
    #text(size:9.3pt, weight:"bold",title)
    #v(3pt)
    #grid(columns:(13pt,)*10,rows:(13pt,)*3,
      ..r.board.slice(17).map(row => row.clusters().map(cell =>
        rect(width:13pt,height:13pt,stroke:0.5pt+gridline,fill:if cell == "#" {blue} else {white})
      )).flatten())
    #v(3pt)
    #plotlabel("Teacher") #num(r.teacher_calibrated) #h(6pt) MLP #num(r.network)
  ]
  grid(columns:(1fr,1fr),gutter:4pt,
    item(diagnostic.best,"(a) Columns 4–6"),
    item(diagnostic.alternative,"(b) Columns 2–4"))
}
#let height-plot() = layout(size => {
  let xx(n) = 22pt + (size.width - 31pt) * ((n - 60) / 38)
  let yy(h) = 127pt - 5pt*h
  block(width:100%,height:153pt,[
    #for h in (0,5,10,15,20) {
      place(top+left, dx:xx(60),dy:yy(h),line(length:xx(98)-xx(60),stroke:0.45pt+gridline))
      place(top+left,dy:yy(h)-3pt,box(width:15pt,align(right,plotlabel(h))))
    }
    #for n in (60,66,69,75,82,90,98) {
      place(top+left,dx:xx(n)-8pt,dy:132pt,box(width:16pt,align(center,plotlabel(n))))
    }
    #for (i,series) in ("p1-parallel","p1-batch").enumerate() {
      let rows = data.trace_660073.at(series).slice(59,98)
      let color = (blue,rust).at(i)
      for (k,r) in rows.enumerate() {
        if k > 0 {
          let prev = rows.at(k - 1)
          place(top+left,line(start:(xx(prev.piece),yy(prev.height)),end:(xx(r.piece),yy(r.height)),stroke:1.25pt+color))
        }
        if not r.matched {
          place(top+left,dx:xx(r.piece)-2.7pt,dy:yy(r.height)-2.7pt,circle(radius:2.7pt,fill:color))
        }
      }
    }
    #place(top+left,plotlabel("Maximum column height (rows)"))
    #place(top+right,text(size:9pt)[#text(fill:blue,"Parallel") #h(15pt) #text(fill:rust,"Batched drop")])
    #place(bottom+center,plotlabel("Placement index"))
  ])
})
