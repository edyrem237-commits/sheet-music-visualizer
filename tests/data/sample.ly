\version "2.24.0"
\header { tagline = ##f }
\paper { indent = 0 line-width = 180\mm ragged-last = ##f }
upper = \relative c'' { \clef treble \key c \major \time 4/4
  c4 d e f | g2 g | a4 f c' a | g1 | f4 e d c | e2 g | d4 e d b | c1 \bar "|." }
lower = \relative c { \clef bass \key c \major \time 4/4
  c2 e | g c, | f a | c, g' | d f | c e | g g, | c1 }
\score { \new PianoStaff << \new Staff \upper \new Staff \lower >> \layout { } }
