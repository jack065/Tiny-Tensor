`default_nettype none

module tt_um_mxfp4_tensor_core (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);

  localparam [1:0] ST_IDLE      = 2'd0;
  localparam [1:0] ST_LOAD_W    = 2'd1;
  localparam [1:0] ST_RUN_GEMM  = 2'd2;
  localparam [1:0] ST_SCALE_OUT = 2'd3;

  localparam [1:0] CMD_PING         = 2'b00;
  localparam [1:0] CMD_LOAD_WEIGHTS = 2'b01;
  localparam [1:0] CMD_LOAD_ACT_RUN = 2'b10;
  localparam [1:0] CMD_CTRL_OP      = 2'b11;

  wire [2:0] fmt_mode     = ui_in[2:0];
  wire       bank_sel     = ui_in[3];
  wire       scale_en     = ui_in[4];
  wire       bus_dir      = ui_in[5];
  wire       bus_strobe   = ui_in[6];
  wire       scale_commit = ui_in[7];

  reg [3:0]         w0 [0:15];
  reg [3:0]         w1 [0:15];
  reg [7:0]         act_buf [0:15];
  reg signed [15:0] acc [0:3];
  reg signed [3:0]  scale_shift;
  reg [2:0]         act_vecs;
  reg [2:0]         run_vec;
  reg [1:0]         run_col;
  reg [3:0]         byte_cnt;
  reg [1:0]         state;
  reg               sub_load_act;
  reg               expect_scale;
  reg [1:0]         scale_idx;
  reg [2:0]         perf_cycle;
  reg               res_pkt_valid;
  reg               ovf_flag;
  reg               bus_strobe_d;
  reg               scale_commit_d;

  wire bus_strobe_rise   = bus_strobe && !bus_strobe_d;
  wire scale_commit_rise = scale_commit && !scale_commit_d;

  function [4:0] dec_op;
    input [3:0] nib;
    input [1:0] kind;
    reg         sgn;
    reg [3:0]   mag;
    begin
      if (kind == 2'd0) begin
        sgn = nib[3];
        case (nib[2:0])
          3'd0: mag = 4'd0;
          3'd1: mag = 4'd1;
          3'd2: mag = 4'd2;
          3'd3: mag = 4'd3;
          3'd4: mag = 4'd4;
          3'd5: mag = 4'd6;
          3'd6: mag = 4'd8;
          3'd7: mag = 4'd12;
        endcase
      end else if (kind == 2'd1) begin
        sgn = nib[3];
        mag = nib[3] ? (4'd0 - nib) : nib;
      end else begin
        sgn = 1'b0;
        mag = nib;
      end
      dec_op = {sgn, mag};
    end
  endfunction

  function signed [8:0] mac_prod;
    input [3:0] wn;
    input [3:0] an;
    input [1:0] wk;
    input [1:0] ak;
    reg [4:0]   dw, da;
    reg [7:0]   pmag;
    begin
      dw   = dec_op(wn, wk);
      da   = dec_op(an, ak);
      pmag = dw[3:0] * da[3:0];
      mac_prod = (dw[4] ^ da[4]) ? -$signed({1'b0, pmag}) : $signed({1'b0, pmag});
    end
  endfunction

  wire [1:0] w_kind = (fmt_mode == 3'd0) ? 2'd0 :
                      ((fmt_mode == 3'd1) || (fmt_mode == 3'd3)) ? 2'd1 : 2'd2;
  wire [1:0] a_kind = (fmt_mode == 3'd0) ? 2'd0 :
                      ((fmt_mode == 3'd1) || (fmt_mode == 3'd4)) ? 2'd1 : 2'd2;

  wire [3:0] act_byte_idx = {run_vec, run_col[1]};
  wire [7:0] act_byte_cur = act_buf[act_byte_idx];
  wire [3:0] cur_act      = run_col[0] ? act_byte_cur[7:4] : act_byte_cur[3:0];

  wire [3:0] w_idx0 = {2'd0, run_col};
  wire [3:0] w_idx1 = {2'd1, run_col};
  wire [3:0] w_idx2 = {2'd2, run_col};
  wire [3:0] w_idx3 = {2'd3, run_col};

  wire [3:0] cur_w0 = bank_sel ? w1[w_idx0] : w0[w_idx0];
  wire [3:0] cur_w1 = bank_sel ? w1[w_idx1] : w0[w_idx1];
  wire [3:0] cur_w2 = bank_sel ? w1[w_idx2] : w0[w_idx2];
  wire [3:0] cur_w3 = bank_sel ? w1[w_idx3] : w0[w_idx3];

  wire signed [8:0] p_r0 = mac_prod(cur_w0, cur_act, w_kind, a_kind);
  wire signed [8:0] p_r1 = mac_prod(cur_w1, cur_act, w_kind, a_kind);
  wire signed [8:0] p_r2 = mac_prod(cur_w2, cur_act, w_kind, a_kind);
  wire signed [8:0] p_r3 = mac_prod(cur_w3, cur_act, w_kind, a_kind);

  wire [3:0]         rsh       = 4'd0 - scale_shift[3:0];
  wire signed [22:0] shifted_l = {{7{acc[0][15]}}, acc[0]} << scale_shift[2:0];
  wire               left_ovf  = (shifted_l[22:15] != {8{acc[0][15]}});

  reg signed [15:0] scaled_out;
  reg               scaled_ovf;
  always @(*) begin
    if (!scale_en || (scale_shift == 4'sd0)) begin
      scaled_out = acc[0];
      scaled_ovf = 1'b0;
    end else if (scale_shift[3]) begin
      scaled_out = acc[0] >>> rsh;
      scaled_ovf = 1'b0;
    end else if (left_ovf) begin
      scaled_out = acc[0][15] ? 16'sh8000 : 16'sh7FFF;
      scaled_ovf = 1'b1;
    end else begin
      scaled_out = shifted_l[15:0];
      scaled_ovf = 1'b0;
    end
  end

  integer i;
  always @(posedge clk) begin
    if (!rst_n) begin
      for (i = 0; i < 16; i = i + 1) begin
        w0[i]      <= 4'd0;
        w1[i]      <= 4'd0;
        act_buf[i] <= 8'd0;
      end
      acc[0]         <= 16'sd0;
      acc[1]         <= 16'sd0;
      acc[2]         <= 16'sd0;
      acc[3]         <= 16'sd0;
      scale_shift    <= 4'sd0;
      act_vecs       <= 3'd0;
      run_vec        <= 3'd0;
      run_col        <= 2'd0;
      byte_cnt       <= 4'd0;
      state          <= ST_IDLE;
      sub_load_act   <= 1'b0;
      expect_scale   <= 1'b0;
      scale_idx      <= 2'd0;
      perf_cycle     <= 3'd0;
      res_pkt_valid  <= 1'b0;
      ovf_flag       <= 1'b0;
      bus_strobe_d   <= 1'b0;
      scale_commit_d <= 1'b0;
    end else begin
      bus_strobe_d   <= bus_strobe;
      scale_commit_d <= scale_commit;

      if (state == ST_SCALE_OUT) begin
        acc[0] <= acc[1];
        acc[1] <= acc[2];
        acc[2] <= acc[3];
        acc[3] <= scaled_out;
        if (scaled_ovf)
          ovf_flag <= 1'b1;
        if (scale_idx == 2'd3) begin
          state         <= ST_IDLE;
          res_pkt_valid <= 1'b1;
          scale_idx     <= 2'd0;
        end else begin
          scale_idx <= scale_idx + 2'd1;
        end
      end else if (state == ST_RUN_GEMM) begin
        acc[0] <= acc[0] + {{7{p_r0[8]}}, p_r0};
        acc[1] <= acc[1] + {{7{p_r1[8]}}, p_r1};
        acc[2] <= acc[2] + {{7{p_r2[8]}}, p_r2};
        acc[3] <= acc[3] + {{7{p_r3[8]}}, p_r3};
        if (run_col == 2'd3) begin
          perf_cycle <= perf_cycle + 3'd1;
          run_col    <= 2'd0;
          if (run_vec == act_vecs) begin
            state   <= ST_IDLE;
            run_vec <= 3'd0;
          end else begin
            run_vec <= run_vec + 3'd1;
          end
        end else begin
          run_col <= run_col + 2'd1;
        end
      end else if (bus_dir) begin
        if (bus_strobe_rise) begin
          acc[0] <= {acc[1][7:0], acc[0][15:8]};
          acc[1] <= {acc[2][7:0], acc[1][15:8]};
          acc[2] <= {acc[3][7:0], acc[2][15:8]};
          acc[3] <= {acc[0][7:0], acc[3][15:8]};
        end
      end else if (scale_commit_rise && (state == ST_IDLE)) begin
        state         <= ST_SCALE_OUT;
        scale_idx     <= 2'd0;
        ovf_flag      <= 1'b0;
        res_pkt_valid <= 1'b0;
      end else if (bus_strobe_rise) begin
        case (state)
          ST_IDLE: begin
            if (expect_scale) begin
              scale_shift  <= uio_in[3:0];
              expect_scale <= 1'b0;
            end else begin
              case (uio_in[7:6])
                CMD_PING: begin
                  acc[0]        <= 16'hA55A;
                  acc[1]        <= 16'sd0;
                  acc[2]        <= 16'sd0;
                  acc[3]        <= 16'sd0;
                  res_pkt_valid <= 1'b1;
                end
                CMD_LOAD_WEIGHTS: begin
                  state         <= ST_LOAD_W;
                  sub_load_act  <= 1'b0;
                  byte_cnt      <= 4'd0;
                  res_pkt_valid <= 1'b0;
                end
                CMD_LOAD_ACT_RUN: begin
                  state         <= ST_LOAD_W;
                  sub_load_act  <= 1'b1;
                  act_vecs      <= uio_in[2:0];
                  byte_cnt      <= 4'd0;
                  res_pkt_valid <= 1'b0;
                end
                CMD_CTRL_OP: begin
                  if (uio_in[1:0] == 2'b00) begin
                    acc[0]        <= 16'sd0;
                    acc[1]        <= 16'sd0;
                    acc[2]        <= 16'sd0;
                    acc[3]        <= 16'sd0;
                    ovf_flag      <= 1'b0;
                    perf_cycle    <= 3'd0;
                    res_pkt_valid <= 1'b0;
                  end else if (uio_in[1:0] == 2'b01) begin
                    state         <= ST_RUN_GEMM;
                    run_vec       <= 3'd0;
                    run_col       <= 2'd0;
                    res_pkt_valid <= 1'b0;
                  end else if (uio_in[1:0] == 2'b10) begin
                    expect_scale  <= 1'b1;
                  end
                end
              endcase
            end
          end

          ST_LOAD_W: begin
            if (sub_load_act) begin
              act_buf[byte_cnt] <= uio_in;
              if (byte_cnt == {act_vecs, 1'b1}) begin
                state   <= ST_RUN_GEMM;
                run_vec <= 3'd0;
                run_col <= 2'd0;
              end else begin
                byte_cnt <= byte_cnt + 4'd1;
              end
            end else begin
              if (bank_sel) begin
                w0[{byte_cnt[2:0], 1'b0}] <= uio_in[3:0];
                w0[{byte_cnt[2:0], 1'b1}] <= uio_in[7:4];
              end else begin
                w1[{byte_cnt[2:0], 1'b0}] <= uio_in[3:0];
                w1[{byte_cnt[2:0], 1'b1}] <= uio_in[7:4];
              end
              if (byte_cnt[2:0] == 3'd7)
                state <= ST_IDLE;
              else
                byte_cnt <= byte_cnt + 4'd1;
            end
          end

          default: state <= ST_IDLE;
        endcase
      end
    end
  end

  assign uo_out[2:0] = perf_cycle;
  assign uo_out[3]   = res_pkt_valid;
  assign uo_out[4]   = (state == ST_RUN_GEMM) || (state == ST_SCALE_OUT);
  assign uo_out[5]   = ovf_flag;
  assign uo_out[7:6] = state;

  assign uio_out = acc[0][7:0];
  assign uio_oe  = {8{bus_dir}};

  wire _unused = &{ena, 1'b0};

endmodule
