\\ Regenerate an independent reference for y^2 = x^3 + x + 1 (LMFDB 496.a1).
\\ Run: gp -fq newform-reference.gp > newform-reference.csv
\\ Newform: https://www.lmfdb.org/ModularForm/GL2/Q/holomorphic/496/2/a/a/
\\ Identify the rational eigenform by its published leading q coefficients.
\\ The selected form and the curve are computed in separate PARI operations.
reference() = {
  my(forms = mfeigenbasis(mfinit([496, 2], 0)));
  my(prefix = [0, 1, 0, 0, 0, -3]);
  my(matches = select(f -> mfcoefs(f, 5) == prefix, forms));
  if (#matches != 1, error("Expected exactly one matching newform"));
  my(coeffs = mfcoefs(matches[1], 997));
  my(curve = ellinit([1, 1]));
  print("p,modular_coefficient");
  forprime(p = 3, 997,
    if (496 % p,
      if (ellap(curve, p) != coeffs[p+1], error(Str("Mismatch at ", p)));
      print(p, ",", coeffs[p+1])
    )
  )
};
iferr(reference(), err, print(err); quit(1));
quit(0);
