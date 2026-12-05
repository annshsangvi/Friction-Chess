import chess
import chess.engine
import os

from friction_engine import select_friction_move, load_weakness_profile
from stockfish_wrapper import StockfishEvaluator

def run_friction_benchmark(profile_path: str, fen_list: list, engine_path: str = "/opt/homebrew/bin/stockfish"):
    print("Initializing benchmark...", flush=True)
    if not os.path.exists(engine_path):
        print(f"Error: Stockfish binary not found at {engine_path}.", flush=True)
        return

    print(f"Starting engine from {engine_path}...", flush=True)
    
    # 1. Load the opponent weakness profile
    profile = load_weakness_profile(profile_path)

    # 2. Initialize the StockfishEvaluator wrapper required by production logic
    with StockfishEvaluator(engine_path=engine_path) as evaluator:
        # Also spin up a direct engine instance to compute the baseline best objective move & score
        with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
            total_cpl_loss = 0
            test_count = len(fen_list)

            print(f"\n--- Running Friction Benchmark using {profile_path} ---", flush=True)

            for idx, fen in enumerate(fen_list, 1):
                board = chess.Board(fen)
                
                # Get baseline best objective move and score
                info_best = engine.analyse(board, chess.engine.Limit(time=0.1))
                best_score = info_best["score"].relative.score(mate_score=10000)
                best_move = info_best["pv"][0] if "pv" in info_best and info_best["pv"] else engine.play(board, chess.engine.Limit(time=0.1)).move

                # Call the actual production select_friction_move function with all required args
                decision = select_friction_move(
                    board_or_fen=board,
                    profile=profile,
                    evaluator=evaluator,
                    max_eval_drop_cp=50
                )
                
                friction_move = decision.chosen.scored_move.move
                cpl_loss = decision.chosen.eval_drop_cp

                total_cpl_loss += cpl_loss
                print(f"Position {idx}: Best = {best_move}, Friction = {friction_move}, Sacrifice = {cpl_loss} cp", flush=True)

            avg_cpl = total_cpl_loss / test_count if test_count > 0 else 0
            print(f"\nBenchmark Complete. Average Centipawn Sacrifice: {avg_cpl:.1f} cp per move.\n", flush=True)

if __name__ == "__main__":
    sample_fens = [
        "r1bqk2r/pppp1ppp/2n5/4p3/1bB1n3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 0 6", # Complex Italian position
        "r1bq1rk1/pppp1ppp/2n2n2/4p3/1bP1P3/2N2N2/PP1P1PPP/R1BQKB1R w KQ - 1 6"   # Open tactical middlegame
    ]
    run_friction_benchmark("TargetPlayer_profile.json", sample_fens)