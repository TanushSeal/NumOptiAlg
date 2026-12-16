module Matrix
  ( Vec
  , Mat          
  , rows
  , cols
  , unMat
  , mkMat
  , transposeMat
  , matVecMul
  , matMul
  , dot
  , norm
  , svd
  , identityMat
  , diagMat
  , main
  ) where

import Data.List (transpose, sortBy)
import qualified Data.List as L
import Data.Ord (comparing)
import Numeric (showFFloat)

type Vec = [Double]

data Mat = Mat
  { rows  :: Int
  , cols  :: Int
  , unMat :: [Vec]
  } deriving (Show, Eq)

mkMat :: [Vec] -> Maybe Mat
mkMat [] = Nothing
mkMat cs@(c:rest)
  | null c = Nothing
  | all (\col -> length col == r) rest = Just (Mat r (length cs) cs)
  | otherwise = Nothing
  where
    r = length c



dot :: Vec -> Vec -> Maybe Double
dot x y
  | length x == length y = Just $ sum (zipWith (*) x y)
  | otherwise            = Nothing



norm :: Vec -> Double
norm x = sqrt $ sum (map (\v -> v * v) x)



transposeMat :: Mat -> Mat
transposeMat m = Mat
  { rows  = cols m
  , cols  = rows m
  , unMat = transpose (unMat m)
  }

matVecMul :: Mat -> Vec -> Maybe Vec
matVecMul m v
  | length v /= cols m = Nothing
  | otherwise          = Just $ L.foldl' (zipWith (+)) zeroVec scaledCols
  where
    zeroVec    = replicate (rows m) 0.0
    scaledCols = zipWith (\scalar col -> map (* scalar) col) v (unMat m)

matMul :: Mat -> Mat -> Maybe Mat
matMul a b
  | cols a /= rows b = Nothing
  | otherwise        = Mat (rows a) (cols b) <$> traverse (matVecMul a) (unMat b)


type ColPair = (Vec, Vec)

-- | Thin SVD: returns (U, singularValues, V) such that A = U * diag(singularValues) * V^T.
-- U and V both have orthonormal columns. When a singular value is 0, its column of U
-- is filled with a unit vector orthogonal to the other columns (see completeBasis).
svd :: Mat -> (Mat, [Double], Mat)
svd a
  | rows a < cols a =
      let (v, sigmas, u) = svd (transposeMat a)
      in (u, sigmas, v)
  | otherwise =
      let m         = rows a
          n         = cols a
          initPairs = zip (unMat a) (unMat (identityMat n))
          final     = runSweeps 100 1e-12 initPairs
          triples   = [ (s, normalize m s w, v)
                      | (w, v) <- final
                      , let s = norm w
                      ]
          sorted    = sortBy (flip (comparing (\(s, _, _) -> s))) triples
          sigmas    = map (\(s, _, _) -> s) sorted
          uCols     = completeBasis m (map (\(_, u, _) -> u) sorted)
          vCols     = map (\(_, _, v) -> v) sorted
      in (Mat m n uCols, sigmas, Mat n n vCols)
  where
    normalize m s w
      | s > 1e-12 = map (/ s) w
      | otherwise = replicate m 0.0

-- Repeat all-pairs sweeps until every column pair is orthogonal within tolerance
runSweeps :: Int -> Double -> [ColPair] -> [ColPair]
runSweeps 0 _ pairs = pairs
runSweeps maxIter tol pairs =
  let (pairs', changed) = sweep tol pairs
  in if changed
       then runSweeps (maxIter - 1) tol pairs'
       else pairs'

-- Recursively orthogonalize the head column against the tail, then sweep the tail
sweep :: Double -> [ColPair] -> ([ColPair], Bool)
sweep _ [] = ([], False)
sweep tol (p : ps) =
  let (p', ps', rotated1) = rotateAgainstAll tol p ps
      (ps'', rotated2)    = sweep tol ps'
  in (p' : ps'', rotated1 || rotated2)

rotateAgainstAll :: Double -> ColPair -> [ColPair] -> (ColPair, [ColPair], Bool)
rotateAgainstAll _ p [] = (p, [], False)
rotateAgainstAll tol p (q : qs) =
  let (p', q', rotated1)   = jacobiStep tol p q
      (p'', qs', rotated2) = rotateAgainstAll tol p' qs
  in (p'', q' : qs', rotated1 || rotated2)

-- Compute and apply a Jacobi rotation to orthogonalize wi and wj
jacobiStep :: Double -> ColPair -> ColPair -> (ColPair, ColPair, Bool)
jacobiStep tol p@(wi, vi) q@(wj, vj)
  | alpha == 0.0 || beta == 0.0            = (p, q, False)
  | abs gamma <= tol * sqrt (alpha * beta) = (p, q, False)
  | otherwise                              = ((wi', vi'), (wj', vj'), True)
  where
    alpha = dotRaw wi wi
    beta  = dotRaw wj wj
    gamma = dotRaw wi wj
    zeta  = (beta - alpha) / (2.0 * gamma)
    t | abs zeta > 1e150 = 1.0 / (2.0 * zeta)
      | zeta >= 0.0      =  1.0 / ( zeta + sqrt (1.0 + zeta * zeta))
      | otherwise        = -1.0 / (-zeta + sqrt (1.0 + zeta * zeta))
    c     = 1.0 / sqrt (1.0 + t * t)
    s     = c * t
    wi'   = zipWith (\x y -> c * x - s * y) wi wj
    wj'   = zipWith (\x y -> s * x + c * y) wi wj
    vi'   = zipWith (\x y -> c * x - s * y) vi vj
    vj'   = zipWith (\x y -> s * x + c * y) vi vj


completeBasis :: Int -> [Vec] -> [Vec]
completeBasis m us = fill (filter (not . isZeroVec) us) us standardBasis
  where
    standardBasis = [ [ if i == j then 1.0 else 0.0 | i <- [0 .. m - 1] ] | j <- [0 .. m - 1] ]

    fill _ [] _ = []
    fill basis (c : cs) cands
      | not (isZeroVec c) = c : fill basis cs cands
      | otherwise = case pick basis cands of
          Just (q, rest) -> q : fill (q : basis) cs rest
          Nothing        -> c : fill basis cs []      -- cannot happen when m >= n

    pick _ [] = Nothing
    pick basis (e : es) =
      let r  = orthAgainst basis (orthAgainst basis e)
          nr = norm r
      in if nr > 1e-6 then Just (map (/ nr) r, es) else pick basis es

    orthAgainst basis x = L.foldl' (\acc q -> zipWith (-) acc (map (* dotRaw q acc) q)) x basis

    isZeroVec = all (== 0.0)

dotRaw :: Vec -> Vec -> Double
dotRaw x y = sum (zipWith (*) x y)

identityMat :: Int -> Mat
identityMat n = Mat n n
  [ [ if r == c then 1.0 else 0.0 | r <- [0 .. n - 1] ]
  | c <- [0 .. n - 1]
  ]

diagMat :: [Double] -> Maybe Mat
diagMat [] = Nothing
diagMat ds = Just $ Mat n n
  [ [ if r == c then d else 0.0 | r <- [0 .. n - 1] ]
  | (c, d) <- zip [0 ..] ds
  ]
  where
    n = length ds


----------------------------------------------------------------------------------------


-- SVD of the 4x4 matrix A
--
-- Run without compiling:   runghc svd.hs
-- Or compile and run:      ghc -O2 -main-is Matrix svd.hs -o svd-run && ./svd-run
----------------------------------------------------------------------------------------

-- | Build a matrix from a list of ROWS (mkMat takes columns).
fromRows :: [Vec] -> Mat
fromRows rs = case mkMat (transpose rs) of
  Just mat -> mat
  Nothing  -> error ("fromRows: not a valid matrix: " ++ show rs)

-- | Pretty-print a matrix row by row, 4 decimal places.
showMat :: Mat -> String
showMat mat = unlines [ "    [ " ++ unwords (map fmt r) ++ " ]" | r <- transpose (unMat mat) ]
  where
    fmt x = let str = showFFloat (Just 4) (if abs x < 5e-5 then 0 else x) ""
            in replicate (8 - length str) ' ' ++ str

main :: IO ()
main = do
  let a = fromRows
        [ [0, 1, 0, 0]
        , [0, 0, 2, 0]
        , [0, 0, 0, 3]
        , [0, 0, 0, 0]
        ]
      (u, sigma, v) = svd a

  putStrLn "A ="       >> putStr (showMat a)
  putStrLn "U ="       >> putStr (showMat u)
  putStrLn ("Singular values = " ++ unwords (map (\x -> showFFloat (Just 4) x "") sigma))
  putStrLn "V ="       >> putStr (showMat v)

  -- Check: U * diag(sigma) * V^T should give back A
  case diagMat sigma >>= matMul u >>= \us -> matMul us (transposeMat v) of
    Just usvt -> do
      putStrLn "U * S * V^T =" >> putStr (showMat usvt)
      let err = maximum (map abs (zipWith (-) (concat (unMat a)) (concat (unMat usvt))))
      putStrLn ("Max |A - U S V^T| = " ++ show err)
    Nothing -> putStrLn "Could not multiply U * S * V^T (dimension mismatch)"
