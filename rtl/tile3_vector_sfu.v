`default_nettype none

module tt_um_vector_sfu (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);

  localparam [2:0] OP_RELU       = 3'd0;
  localparam [2:0] OP_LEAKY_RELU = 3'd1;
  localparam [2:0] OP_SILU       = 3'd2;
  localparam [2:0] OP_MAXPOOL    = 3'd3;
  localparam [2:0] OP_AVGPOOL    = 3'd4;
  localparam [2:0] OP_EW_ADD     = 3'd5;
  localparam [2:0] OP_EW_MUL     = 3'd6;
  localparam [2:0] OP_OZAKI_ACC  = 3'd7;

  wire [2:0] sfu_op     = ui_in[2:0];
  wire [1:0] shift_cfg  = ui_in[4:3];
  wire       bus_dir    = ui_in[5];
  wire       bus_strobe = ui_in[6];
  wire       sfu_start  = ui_in[7];

  reg signed [15:0] op_a;
  reg signed [15:0] op_b;
  reg signed [23:0] acc24;
  reg signed [31:0] mul_acc;
  reg [7:0]         y_int8;
  reg [3:0]         argmax_idx;
  reg [3:0]         pool_cnt;
  reg [3:0]         mul_cnt;
  reg [1:0]         wr_idx;
  reg [1:0]         rd_idx;
  reg               pool_init;
  reg               sfu_busy;
  reg               silu_mode;
  reg               sfu_valid;
  reg               sfu_sat;
  reg               bus_strobe_d;
  reg               sfu_start_d;

  wire bus_strobe_rise = bus_strobe && !bus_strobe_d;
  wire sfu_start_rise  = sfu_start && !sfu_start_d;

  wire signed [15:0] sig_raw = 16'sd128 + {{3{op_a[15]}}, op_a[15:3]};
  wire [7:0]         sig_8   = (sig_raw < 16'sd0) ? 8'd0 :
                               (sig_raw > 16'sd255) ? 8'd255 : sig_raw[7:0];

  wire               is_sub   = !silu_mode && (mul_cnt == 4'd15);
  wire signed [16:0] hi17     = {mul_acc[31], mul_acc[31:16]};
  wire signed [16:0] a17      = {op_a[15], op_a};
  wire signed [16:0] sum17    = op_b[0] ? (is_sub ? (hi17 - a17) : (hi17 + a17)) : hi17;
  wire signed [31:0] mul_next = {sum17, mul_acc[15:1]};

  wire signed [31:0] mul_val = silu_mode ? {{16{mul_next[31]}}, mul_next[31:16]} : mul_next;

  wire signed [23:0] acc_term = ((sfu_op == OP_AVGPOOL) || (shift_cfg == 2'd0)) ? {{8{op_a[15]}}, op_a} :
                                (shift_cfg == 2'd1) ? {{4{op_a[15]}}, op_a, 4'd0} :
                                                      {op_a, 8'd0};
  wire signed [24:0] acc_sum  = {acc24[23], acc24} + {acc_term[23], acc_term};
  wire               oz_ovf   = (acc_sum > 25'sd8388607) || (acc_sum < -25'sd8388608);
  wire signed [23:0] oz_sat   = (acc_sum > 25'sd8388607) ? 24'sh7FFFFF :
                                (acc_sum < -25'sd8388608) ? -24'sh800000 : acc_sum[23:0];

  wire signed [15:0] max_next = (!pool_init || (op_a > $signed(acc24[15:0]))) ? op_a : $signed(acc24[15:0]);
  wire signed [16:0] add_sum  = {op_a[15], op_a} + {op_b[15], op_b};
  wire signed [15:0] relu_in  = (op_a < 16'sd0) ? 16'sd0 : op_a;
  wire signed [15:0] lrelu_in = (op_a < 16'sd0) ? (op_a >>> 3) : op_a;

  reg signed [23:0] comb_pre;
  always @(*) begin
    case (sfu_op)
      OP_RELU:       comb_pre = {{8{relu_in[15]}}, relu_in};
      OP_LEAKY_RELU: comb_pre = {{8{lrelu_in[15]}}, lrelu_in};
      OP_MAXPOOL:    comb_pre = {{8{max_next[15]}}, max_next};
      OP_AVGPOOL:    comb_pre = acc_sum[23:0];
      OP_EW_ADD:     comb_pre = {{7{add_sum[16]}}, add_sum};
      default:       comb_pre = 24'sd0;
    endcase
  end

  wire signed [31:0] sh_in  = sfu_busy ? mul_val : {{8{comb_pre[23]}}, comb_pre};
  wire signed [27:0] sh_out = (shift_cfg == 2'd0) ? sh_in[31:4] :
                              (shift_cfg == 2'd1) ? {{2{sh_in[31]}}, sh_in[31:6]} :
                              (shift_cfg == 2'd2) ? {{4{sh_in[31]}}, sh_in[31:8]} :
                                                    {{6{sh_in[31]}}, sh_in[31:10]};
  wire               sat_c  = (sh_out > 28'sd127) || (sh_out < -28'sd128);
  wire [7:0]         int8_c = (sh_out > 28'sd127) ? 8'h7F :
                              (sh_out < -28'sd128) ? 8'h80 : sh_out[7:0];

  always @(posedge clk) begin
    if (!rst_n) begin
      op_a         <= 16'sd0;
      op_b         <= 16'sd0;
      acc24        <= 24'sd0;
      mul_acc      <= 32'sd0;
      y_int8       <= 8'd0;
      argmax_idx   <= 4'd0;
      pool_cnt     <= 4'd0;
      mul_cnt      <= 4'd0;
      wr_idx       <= 2'd0;
      rd_idx       <= 2'd0;
      pool_init    <= 1'b0;
      sfu_busy     <= 1'b0;
      silu_mode    <= 1'b0;
      sfu_valid    <= 1'b0;
      sfu_sat      <= 1'b0;
      bus_strobe_d <= 1'b0;
      sfu_start_d  <= 1'b0;
    end else begin
      bus_strobe_d <= bus_strobe;
      sfu_start_d  <= sfu_start;

      if (!bus_dir)
        rd_idx <= 2'd0;
      else if (bus_strobe_rise)
        rd_idx <= (rd_idx == 2'd2) ? 2'd0 : (rd_idx + 2'd1);

      if (sfu_busy) begin
        mul_acc <= mul_next;
        op_b    <= {1'b0, op_b[15:1]};
        if ((silu_mode && (mul_cnt == 4'd7)) || (!silu_mode && (mul_cnt == 4'd15))) begin
          sfu_busy  <= 1'b0;
          sfu_valid <= 1'b1;
          y_int8    <= int8_c;
          sfu_sat   <= sat_c;
        end else begin
          mul_cnt <= mul_cnt + 4'd1;
        end
      end else if (sfu_start_rise) begin
        wr_idx <= 2'd0;
        rd_idx <= 2'd0;
        if (sfu_op == OP_SILU) begin
          sfu_busy  <= 1'b1;
          silu_mode <= 1'b1;
          mul_cnt   <= 4'd0;
          mul_acc   <= 32'sd0;
          op_b      <= {8'd0, sig_8};
          sfu_valid <= 1'b0;
        end else if (sfu_op == OP_EW_MUL) begin
          sfu_busy  <= 1'b1;
          silu_mode <= 1'b0;
          mul_cnt   <= 4'd0;
          mul_acc   <= 32'sd0;
          sfu_valid <= 1'b0;
        end else if (sfu_op == OP_OZAKI_ACC) begin
          if (shift_cfg == 2'd3) begin
            acc24      <= 24'sd0;
            pool_init  <= 1'b0;
            pool_cnt   <= 4'd0;
            argmax_idx <= 4'd0;
            sfu_sat    <= 1'b0;
            sfu_valid  <= 1'b0;
          end else begin
            acc24     <= oz_sat;
            sfu_sat   <= sfu_sat || oz_ovf;
            sfu_valid <= 1'b1;
          end
        end else begin
          y_int8    <= int8_c;
          sfu_sat   <= sat_c;
          sfu_valid <= 1'b1;
          if (sfu_op == OP_MAXPOOL) begin
            acc24[15:0] <= max_next;
            if (!pool_init || (op_a > $signed(acc24[15:0])))
              argmax_idx <= pool_cnt;
            pool_init <= 1'b1;
            pool_cnt  <= pool_cnt + 4'd1;
          end else if (sfu_op == OP_AVGPOOL) begin
            acc24 <= acc_sum[23:0];
          end
        end
      end else if (bus_strobe_rise && !bus_dir) begin
        case (wr_idx)
          2'd0: op_a[7:0]  <= uio_in;
          2'd1: op_a[15:8] <= uio_in;
          2'd2: op_b[7:0]  <= uio_in;
          2'd3: op_b[15:8] <= uio_in;
        endcase
        wr_idx <= wr_idx + 2'd1;
      end
    end
  end

  assign uo_out[3:0] = sfu_busy ? mul_cnt : argmax_idx;
  assign uo_out[4]   = sfu_busy;
  assign uo_out[5]   = sfu_valid;
  assign uo_out[6]   = sfu_sat;
  assign uo_out[7]   = 1'b0;

  assign uio_out = (sfu_op != OP_OZAKI_ACC) ? y_int8 :
                   (rd_idx == 2'd0) ? acc24[7:0] :
                   (rd_idx == 2'd1) ? acc24[15:8] :
                                      acc24[23:16];
  assign uio_oe  = {8{bus_dir}};

  wire _unused = &{ena, mul_acc[0], sh_in[3:0], 1'b0};

endmodule
