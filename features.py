import pandas as pd
import numpy as np

def create_wnba_features(df):
    """
    Significantly improved feature engineering for WNBA betting model.
    Focus on rolling efficiency, matchup-specific stats, momentum, and betting context.
    """
    df = df.copy()
    df['game_date'] = pd.to_datetime(df['game_date'])
    df = df.sort_values('game_date')
    
    # Target variables
    df['home_win'] = (df['home_score'] > df['away_score']).astype(int)
    df['home_margin'] = df['home_score'] - df['away_score']
    df['total_points'] = df['home_score'] + df['away_score']
    
    # === TEAM ROLLING STATS (Last 5, 10, 20 games) ===
    for window in [5, 10, 20]:
        for team in ['home', 'away']:
            team_col = f'{team}_team'
            
            # Win rates
            df[f'{team}_win_rate_{window}'] = df.groupby(team_col)['home_win' if team == 'home' else 'home_win'].transform(
                lambda x: x.rolling(window, min_periods=3).mean()
            )
            
            # Points scored / allowed
            df[f'{team}_pts_scored_{window}'] = df.groupby(team_col)[f'{team}_score'].transform(
                lambda x: x.rolling(window, min_periods=3).mean()
            )
            df[f'{team}_pts_allowed_{window}'] = df.groupby(team_col)[f'{"home" if team == "away" else "away"}_score'].transform(
                lambda x: x.rolling(window, min_periods=3).mean()
            )
            
            # Offensive / Defensive efficiency proxy
            df[f'{team}_eff_{window}'] = df[f'{team}_pts_scored_{window}'] - df[f'{team}_pts_allowed_{window}']
    
    # Rest & Fatigue
    df['rest_diff'] = df['home_rest'] - df['away_rest']
    df['home_back_to_back'] = (df['home_rest'] == 1).astype(int)
    df['away_back_to_back'] = (df['away_rest'] == 1).astype(int)
    
    # Head-to-head momentum (last 3 meetings)
    df['h2h_home_win_rate'] = df.groupby(['home_team', 'away_team'])['home_win'].transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )
    
    # === ODDS-BASED FEATURES (Key for +EV modeling) ===
    if 'home_odds' in df.columns:
        df['home_favorite'] = (df['home_odds'] < 0).astype(int)
        df['odds_strength'] = df['home_odds'].abs() / 100.0
        df['implied_prob_home'] = df['home_odds'].apply(
            lambda o: abs(o) / (abs(o) + 100) if o < 0 else 100 / (o + 100) if pd.notna(o) else 0.5
        )
        df['odds_movement_proxy'] = df['home_odds'].rolling(5, min_periods=1).mean()  # simple line movement
        
    # Spread features
    if 'home_spread' in df.columns:
        df['home_spread_value'] = df['home_spread']
        df['spread_implied_edge'] = df.get('home_win_rate_10', 0.5) - (df['home_spread'].apply(
            lambda s: (s > 0).astype(int) * 0.5 + 0.5
        ))  # rough edge proxy
        
    # Totals / Over/Under
    if 'total_line' in df.columns:
        df['total_line'] = df['total_line']
        df['projected_total'] = df['home_pts_scored_10'] + df['away_pts_scored_10']
        df['total_edge'] = df['projected_total'] - df['total_line']
    
    # Feature list (expandable) - Now includes strong odds integration
    feature_cols = [
        # Rolling performance
        'home_win_rate_10', 'away_win_rate_10',
        'home_eff_10', 'away_eff_10',
        'home_pts_scored_10', 'away_pts_scored_10',
        # Rest & fatigue
        'rest_diff', 'home_back_to_back', 'away_back_to_back',
        # Matchup
        'h2h_home_win_rate',
        # === ODDS INTEGRATION (CRITICAL FOR EDGE) ===
        'home_favorite', 'odds_strength', 'implied_prob_home', 'odds_movement_proxy',
        # Spread & Totals
        'home_spread_value', 'spread_implied_edge',
        'total_line', 'total_edge'
    ]
    
    # Fill NaNs with league average (simple imputation)
    for col in feature_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mean())
    
    return df, feature_cols